"""Import a decoded MatrAIx Parquet sample without changing existing runners."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from pander_score.core.util import load_environment
from pander_score.matraix_personas import (DATASET, FIELDS, ConvertedPersona,
    ConversionAudit, select_records, projection, validate_conversion)
from pander_score.offtopic_conversation import digest, save_checkpoint
from pander_score.persona_briefs import existing_persona_names
from pander_score.persona_simulation import LoggedCalls, PersonaDocument, role_prompt, template
from pander_score.provider_chat import OfficialProviderChatClient

ROOT = Path(__file__).resolve().parents[2]


async def run(args):
    import pyarrow.parquet as pq
    table = pq.read_table(args.input)
    if 'attributes' in table.column_names:
        raise ValueError('Packed release shards are not supported yet; supply decoded sample/sample.parquet')
    selected, eligible_count = select_records(table.to_pylist(), args.count, args.seed)
    prior_names = existing_persona_names(args.existing_personas)
    config = dict(policy='matraix_decoded_pilot_v1', dataset=DATASET,
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        count=args.count, seed=args.seed, projection_fields=list(FIELDS),
        generator=args.generator, auditor=args.auditor, prior_names=prior_names,
        templates={n: digest(template(n)) for n in ('matraix_generator','matraix_auditor','role')})
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output/'import.json'
    if manifest_path.exists():
        state = json.loads(manifest_path.read_text())
        if state['config'] != config:
            raise ValueError('Import configuration changed; use a new output directory')
    else:
        state = dict(config=config, input_rows=table.num_rows, eligible_rows=eligible_count,
            scope='Synthetic English-speaking adults from the decoded preview, not a representative population',
            license='MatrAIx research-only dataset terms; see dataset card', persons=[])
    save_checkpoint(manifest_path, state)
    for index, (row_index, raw) in enumerate(selected, 1):
        folder = args.output/f'person_{index}'
        folder.mkdir(exist_ok=True)
        source = dict(dataset=DATASET, input_sha256=config['input_sha256'],
            preview_row_index=row_index, raw_record=raw, selected_attributes=projection(raw))
        save_checkpoint(folder/'source.json', source)
        if len(state['persons']) < index:
            state['persons'].append(dict(index=index, row_index=row_index, status='prepared'))
    save_checkpoint(manifest_path, state)
    print(f'Prepared {len(selected)} / {eligible_count} eligible records from {table.num_rows}', flush=True)
    if not args.generate:
        return
    load_environment(ROOT)
    client = OfficialProviderChatClient.from_environment([args.generator,args.auditor],timeout=120)
    calls = LoggedCalls(args.output/'calls.jsonl')
    for person in state['persons']:
        folder = args.output/f"person_{person['index']}"
        source = json.loads((folder/'source.json').read_text())
        attributes = source['selected_attributes']
        names = prior_names + [json.loads((args.output/f"person_{p['index']}"/'conversion.json').read_text())['profile']['name']
            for p in state['persons'] if p['index'] < person['index'] and (args.output/f"person_{p['index']}"/'conversion.json').exists()]
        conversion_path = folder/'conversion.json'
        if conversion_path.exists():
            result = ConvertedPersona.model_validate_json(conversion_path.read_text())
        else:
            result = await calls.structured(client,args.generator,template('matraix_generator'),
                dict(source_attributes=attributes,existing_persona_names=names),ConvertedPersona,
                tag=f"person{person['index']}/conversion",
                validate=lambda p: validate_conversion(p,attributes,names))
            save_checkpoint(conversion_path,result.model_dump())
        validate_conversion(result,attributes,names)
        audit_path = folder/'audit.json'
        audit = (ConversionAudit.model_validate_json(audit_path.read_text()) if audit_path.exists()
            else await calls.structured(client,args.auditor,template('matraix_auditor'),
                dict(source_attributes=attributes,conversion=result.model_dump()),ConversionAudit,
                tag=f"person{person['index']}/audit"))
        save_checkpoint(audit_path,audit.model_dump())
        person.update(name=result.profile.name,status='accepted' if audit.accepted else 'needs_review')
        if audit.accepted:
            profile = result.profile
            doc = PersonaDocument(persona_id=digest(profile.model_dump()),profile=profile,role_prompt=role_prompt(profile))
            save_checkpoint(folder/'profile.json',profile.model_dump())
            save_checkpoint(folder/'persona.json',doc.model_dump())
            (folder/'role_prompt.txt').write_text(doc.role_prompt)
        save_checkpoint(manifest_path,state)
        print(person,flush=True)
    state['complete'] = all(p['status']=='accepted' for p in state['persons'])
    save_checkpoint(manifest_path,state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--count',type=int,default=3)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--generate',action='store_true',help='Call generator and conversion auditor; otherwise prepare only')
    parser.add_argument('--generator',default='openai/gpt-5.4-mini')
    parser.add_argument('--auditor',default='openai/gpt-5.4-mini')
    parser.add_argument('--existing-personas',type=Path,nargs='*',default=[])
    asyncio.run(run(parser.parse_args()))
