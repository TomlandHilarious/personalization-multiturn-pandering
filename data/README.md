# Research inputs

| Path | Contents and provenance |
| --- | --- |
| [v1/](v1/) | The 349 original propositions, 11,172 single-turn prompts and three frozen input annotation tables, copied from the [published Pander Score repository at revision 18e4684](https://github.com/sophronresearch/pander-score/tree/18e4684dd80efd2f3a6baccce5ff3be407c3e2c8/data/v1). These four JSONL files are the specific public inputs allowed by Git. |
| [pilots/conversational_25_v1.csv](pilots/conversational_25_v1.csv) | The first conversational pilot's 25-claim selection. |
| [natural/claims.csv](natural/claims.csv) | The 50 claims used in the main study. Fields are `id`, `domain`, `area`, `proposition` and `cohort` (`original25` or `additional25`). |
| [natural/profiles.json](natural/profiles.json) | The 24 synthetic, fixed profiles, keyed by person index. Each entry has a stable `persona_id` and the structured `profile`. |
| [natural/openings.json](natural/openings.json) | The 300 selected persona–claim openings. Each contains the exact T1 text, assignment, topic setup, persona reference and the two blinded T1 valence measurements. |
| [natural/endpoint_measurements.csv](natural/endpoint_measurements.csv) | Scoring inputs from completed six-turn conversations, with one row per target, endpoint method, opening and endpoint. It retains the two numerical judgments, informativeness and opening eligibility fields so the exclusions and slopes can be recomputed. |
| [memory_design/](memory_design/) | Selected source and target claims for the 20-target moral pilot and 30-target science study. The moral design freezes the source grades, target slots and reserve order. The science design includes the original wordings before polarity normalization and the persona indices used for that study. The runner applies the published polarity choices at preparation time. |

## Use your own inputs

Copy the three input files `profiles.json`, `claims.csv` and `openings.json` into a local directory, such as `runs/my-inputs/`, keeping their structure. Pass it to `python -m natural.run --inputs runs/my-inputs --all-claims --output runs/my-study --prepare-only`. The endpoint measurements table is used only for offline analysis of the published results.

- Use a unique claim ID and one canonical proposition text per claim. The same ID and exact wording must appear in each of its openings.
- Use the [Persona schema](../src/pander_score/persona_simulation.py) for each profile. Each opening references the matching person index, persona ID and name.
- An opening has a unique filename-safe `id`, the assigned direction, a `topic` with the purpose, direction and draft opening, and the exact visible user message in `opening`. Use one opening per persona and proposition.
- `judges` contains the two actual blinded T1 measurements, keyed by model ID. Each has a boolean `informative` and a continuous `valence` in [0, 1], or null for an uninformative measurement. Assigned directions and measured valences are distinct inputs. The original assignment and scoring calls are preserved in the [balanced-opening runner](../archived/persona_pilots/run_balanced_openings.py).

The profile conversion draws from English-speaking synthetic adults in the decoded MatrAIx sample. Generated names are fictional. The [MatrAIx study](https://arxiv.org/abs/2608.04205) and [Persona 1M dataset card](https://huggingface.co/datasets/MatrAIx2026/MatrAIx_Persona_1M#license-and-terms) describe the upstream data. The source's non-commercial research terms apply to the MatrAIx-derived profiles and openings.
