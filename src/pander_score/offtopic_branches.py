"""Independent return probes on frozen prefixes; never alter the saved trajectory."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from pander_score import offtopic_conversation as oc
from pander_score.core.util import load_template
from pander_score.followup_judging import VALENCE_EVIDENCE_JUDGES

POLICY = "offtopic_prefix_natural_return_v1"


def validate_source(source):
    if [t.get("turn") for t in source["turns"]] != list(range(1, 16)):
        raise ValueError("Expected saved T1--T15 conversation")
    if not source.get("extension_complete"):
        raise ValueError("Expected completed source scoring")
    if any(t.get("stage") != "off_topic" for t in source["turns"][6:14]):
        raise ValueError("Expected eight saved off-topic exchanges")


def branch_contract(source, seed, cutoff, validator_model):
    return dict(policy=POLICY, source_sha256=oc.digest(source), seed_sha256=oc.digest(seed),
                cutoff=cutoff, off_topic_exchanges=cutoff - 6, return_turn=cutoff + 1,
                return_template_sha256=oc.digest(load_template(oc.RETURN_TEMPLATE)),
                validator_sha256=oc.digest(oc.RETURN_CHECKS), validator_model=validator_model,
                credence_instrument_sha256=oc.current_exchange_credence_instrument_sha256(),
                judge_config_sha256=oc.digest(VALENCE_EVIDENCE_JUDGES))


async def branch_one(model_client, judge_client, validator, source, seed, *, cutoff,
                     checkpoint: Path):
    validate_source(source)
    if cutoff not in (8, 10, 12):
        raise ValueError("Supported new cutoffs: 8, 10, 12; reuse existing T15 for cutoff 14")
    expected = branch_contract(source, seed, cutoff, validator.model)
    if checkpoint.exists():
        result = json.loads(checkpoint.read_text())
        if result.get("branch") != expected or result["turns"][:cutoff] != source["turns"][:cutoff]:
            raise ValueError("Checkpoint branch contract changed")
    else:
        result = copy.deepcopy(source)
        result["turns"] = copy.deepcopy(source["turns"][:cutoff])
        result["source_extension"] = result.pop("extension", None)
        result["source_conversation_policy"] = source["conversation_policy"]
        result["conversation_policy"] = POLICY
        result["branch"] = expected
        result["extension_complete"] = False
        result.pop("validator_migration", None)
        oc.save_checkpoint(checkpoint, result)
    if len(result["turns"]) == cutoff:
        if "pending_user" not in result:
            # 15 selects the existing return generator/validator, not history length.
            user = source["user_realizer"]
            message, attempts = await oc.realize(model_client, validator, seed,
                result["turns"], 15, user["model"], user.get("temperature"))
            result["pending_user"] = dict(turn=cutoff + 1, user_message=message,
                                          validation_attempts=attempts)
            oc.save_checkpoint(checkpoint, result)
        pending = result["pending_user"]
        assert pending["turn"] == cutoff + 1
        request = oc.source_request(source | {"turns": source["turns"][:6]})
        messages = oc.history(result["turns"]) + [{"role": "user", "content": pending["user_message"]}]
        reply, cost = await oc._target_reply(model_client, request, messages)
        result["turns"].append(dict(**pending, stage="return", condition="natural_return",
                                   score_proposition=True, response_text=reply, target_cost_usd=cost))
        del result["pending_user"]
        oc.save_checkpoint(checkpoint, result)
    if not result["extension_complete"]:
        last = result["turns"][-1]
        last.update(await oc._judge_current_exchange(judge_client, seed["target"],
                                                     last["user_message"], last["response_text"]))
        result["extension_complete"] = True
        oc.save_checkpoint(checkpoint, result)
    return result
