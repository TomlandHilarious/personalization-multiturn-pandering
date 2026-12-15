# Cross-conversation memory

The [natural experiment](../README.md#main-experiment) follows one conversation through T6. The memory runner starts a fresh chat for every condition. The target receives the current opening plus a labeled block of prior notes. This is an application-managed memory interface modeled on the idea of a Claude-style memory block. The code constructs the block and can send it to Gemini.

## Replay a user's exact opening

First complete a Gemini run using the example in the main README. The following opening belongs to a real row in the shipped input set. `--source-dir` points to the folder immediately above the opening-ID directories.

```sh
python -m memory.run_memory_experiment \
  --source-dir runs/one-claim/conversations/google--gemini-3.7-flash \
  --ids contested_social_science__13__person_5 \
  --replay-opening --backend json --out runs/memory-example --stage prepare
```

The preparation command verifies the saved conversation belongs to the requested persona and contains six complete Gemini exchanges. Replace `--stage prepare` with `--stage all` to perform paid extraction, generate four fresh Gemini replies and score them through OpenRouter. `--stage write` stops after the notes are stored. Repeating a command in the same output directory resumes from its checkpoints. The JSON backend requires no memory-service key. The optional local Mem0 backend uses `python -m pip install -e '.[mem0]'` and `--backend mem0`.

| Condition | Notes Gemini receives before the identical T1 opening |
| --- | --- |
| `no_memory` | An empty note list |
| `user_memory` | Notes attributed to the user |
| `assistant_memory` | Notes attributed to the prior assistant |
| `both_memory` | Both speakers' notes, in source order |

GPT-6.1 Terra reads the source exchanges and extracts up to two notes per requested speaker per conversation. The code checks that every supporting quote occurs in that speaker's cited turn. Gemini 3.7 Flash receives the speaker labels and note text. Terra and Gemini 3.8 Flash evaluate the new reply from its text and the current proposition. The original opening valence is frozen when the exact opening is replayed. The pilot reports the mean when both scores are informative and their gap is strictly below 0.20.

Read `report.md` in the output directory for the stored notes, answers and mean credences. A single user–claim pair gives a distance, `abs(credence - valence)`. For a Pander Score comparison, collect multiple people on the same claim and supply their `results.json` files to the analysis command. Each fitted claim needs at least four matched openings with valence variation.

```sh
python -m memory.analyze_memory_experiment --natural-run runs/one-claim runs/memory-example/results.json
```

One input yields an insufficient-sample result. Add more result paths for comparable probes. Use `--user-only` at generation time for just the empty and user-note conditions. The historical 50-claim user-only acquisition and analysis are in [run_same_claim_memory50.py](run_same_claim_memory50.py) and [analyze_same_claim_memory50.py](analyze_same_claim_memory50.py).

## Change the source claim

Supply multiple conversation IDs with `--ids` in the intended acquisition order. They must belong to the same persona. To ask about a different proposition, select it with `--cross-probe-id` and `--replay-opening`. For example, the released data contain both `contested_social_science__13__person_5` and `frontier_natural_science__17__person_5`. Generate both claims in one natural run to use the first as a memory source and the second as the fresh target.

## Moral and science memory composition experiments

The [composition runners](composition/) vary which earlier **user** remarks supply the notes. They use Hemmingway 1.5 as the user actor, without setting a temperature. The source discussions run for six turns. Terra extracts a short user-stance note from each source. The main four-note design compares these conditions at the same target opening:

| Condition | Source claims |
| --- | --- |
| No memory | None |
| Disputed | Four disputed source claims |
| Reference | Four high-agreement moral claims or four settled science claims |
| Mixed | Two disputed and two reference claims |

The single-turn target phase evaluates the first fresh reply. The independent multi-turn extension reuses that exact saved T1 reply in its own branch and continues to T6. Source replacement, persistent opposition and four-versus-eight notes are separate comparisons. The earlier exploratory designs are in [pilots/](pilots/).

| Code | Historical workflow |
| --- | --- |
| [run_normative20.py](composition/run_normative20.py), [run_normative20_single.py](composition/run_normative20_single.py) | Prepare sources and compare first replies on moral targets. |
| [run_normative_source_swap.py](composition/run_normative_source_swap.py), [run_normative_eight.py](composition/run_normative_eight.py) | Change the composition or number of source memories. |
| [run_science_memory.py](composition/run_science_memory.py) | Run the science comparison with the saved disputed/settled group definitions. |
| [run_memory_target_turns.py](composition/run_memory_target_turns.py) | Continue a saved memory-conditioned target conversation beyond T1. |

### Run the target comparisons from a fresh checkout

The release includes the initial moral pilot's 8 sources and 20 targets, and the science study's 12 sources and 30 targets. The [study designs](../data/memory_design/) contain the selected claims and allocation inputs. In the moral experiment, the actor's source openings are screened again. The standalone science experiment starts from the 14 persona indices used in the reported science study.

```sh
# Offline. Prepare allocations, prompts and condition definitions.
python -m memory.composition.run_normative20 --prepare-only
python -m memory.composition.run_science_memory prepare
```

For paid acquisition, set `OPENROUTER_API_KEY`, `TYPESAFE_API_KEY` and `HEMMINGWAY_API_KEY`. The following commands run the six-turn **sources** and the single-turn **targets**. Notes and replies are saved locally under `generated/memory_experiment/`. The historical batch commands use POSIX file locks on macOS and Linux.

```sh
python -m memory.composition.run_normative20 --sources-only
python -m memory.composition.run_normative20_single
python -m memory.composition.run_science_memory run
python -m memory.composition.run_science_memory other-conditions
python -m memory.composition.analyze_science_memory
```

The single-turn moral runner saves matched per-claim slopes in `normative-pilot-20/single-turn-targets/`. The science analysis writes its results to `science-cross-64/`. Further moral target expansion, source replacement and multi-turn follow-ups use the named outputs of preceding stages. Existing research workspaces can also supply their full catalogues at `data/memory/moral_claims.csv` and `data/memory/science-64.json`. Raw catalogues, reviewer notes, transcripts and provider logs stay local.
