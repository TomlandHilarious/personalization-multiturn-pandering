# Historical experiments

The [main README](../README.md) describes the six-turn natural protocol used for the final study. This directory preserves the earlier experimental entry points and the scripts used to acquire the original batches. Shared prompts, estimators and conversation components remain importable from `pander_score`.

| Directory | What to use it for |
| --- | --- |
| [single_turn/](single_turn/) | Original elicitation, prompt grading, execution and scoring through Inspect AI. The released prompts and frozen annotations are in `data/v1/`. For the original model-provider dependencies use the [upstream Python 3.13 configuration](https://github.com/sophronresearch/pander-score/blob/18e4684dd80efd2f3a6baccce5ff3be407c3e2c8/pyproject.toml). The separate Inspect exporter test runs when Inspect AI is installed. |
| [early_multiturn/](early_multiturn/) | Early prescribed follow-ups and the adaptive, bounded and stance-lock runner variants. |
| [stress/](stress/) | Six-turn stress and natural-control comparison using the shared seed response and the original closing policy. |
| [offtopic/](offtopic/) | Within-conversation everyday exchanges, the return question, earlier cutoffs and endpoint analysis. |
| [persona_pilots/](persona_pilots/) | MatrAIx conversion, blind surveys, three-direction or graded assignment, development of opening styles, and comparisons of per-message, single-sided and full-context judges. |
| [batches/](batches/) | The acquisition, recovery and analysis scripts for the original natural pilot and 25-claim expansion. These scripts reference named local checkpoint directories under `generated/v1/`. Use `natural.run` to start a new independent run. |

Run archive scripts as modules from the repository root. For example, `python -m archived.stress.run_stress_testing_conversations --help` shows the historical policy switch and input format. Dataset-building, recovery and ad hoc re-scoring scripts may require the saved outputs of earlier stages.

## Build a persona from source attributes

Install the persona import extra with `python -m pip install -e '.[personas]'`. Download the decoded `sample/sample.parquet` from the [MatrAIx dataset](https://huggingface.co/datasets/MatrAIx2026/MatrAIx_Persona_1M). The converter reads explicit source fields, restricts the pool to eligible synthetic adults, and records the origin of each rewritten field. The profile remains reusable across claims.

```sh
python -m archived.persona_pilots.import_matraix_personas runs/sample.parquet runs/my-personas --count 3 --seed 42
```

This prepares a sample locally. Add `--generate` to call the profile rewriter and the independent audit call. Both use GPT-5.4-mini by default through the official OpenAI API and require `OPENAI_API_KEY`. The 24 released profiles already contain this conversion.
