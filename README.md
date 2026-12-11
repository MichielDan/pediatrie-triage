# Pediatric triage (NL): zero-shot vs SFT-LoRA vs SFT+GRPO

Course project for Advanced NLP (KU Leuven), team Michiel Daneels + Lars Lagauw.
A Dutch/Flemish parent's message about a sick child goes in. The model returns JSON with urgency **U1–U5**, alarm symptoms (codes A01–A23) and a short rationale.
Base model: Qwen3.5-0.8B (the plan said Qwen3-1.7B). GRPO uses an asymmetric reward: −cost matrix (under-triage of U1–U2 is penalized heavily) + alarm-symptom bonus + valid-JSON reward.

> Research material only. NOT a medical device. Training data is synthetic and has silver (LLM) labels. The test set has pediatrician gold labels and is not in this repository.

## Release (v1.0)
- Model: [Michiel1/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO](https://huggingface.co/Michiel1/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO) (grpo_v2 seed 2, chosen on dev cost; SFT seed 2 adapter for comparison). The name starts with "Llama" because the Llama 3.3 license requires it for models trained on Llama outputs (our silver labels).
- Dataset: [Michiel1/pediatrie-triage-nl](https://huggingface.co/datasets/Michiel1/pediatrie-triage-nl) (gated; configs `train` and `eval`)
- Demo: [Michiel1/pediatrie-triage-demo](https://huggingface.co/spaces/Michiel1/pediatrie-triage-demo)
- Built with `python src/build_release.py {dataset,model,space}`; cards and the demo app are in `release/`.

## Setup
```bash
python3.12 -m venv ~/.venvs/pediatrie && source ~/.venvs/pediatrie/bin/activate
pip install -r requirements.txt      # on CUDA: install the matching torch build first
python -m pytest tests/              # reward + metrics unit tests
```

## Run
```bash
python main.py                                   # split -> SFT (3 seeds) -> GRPO (3 seeds) -> zero-shot -> eval -> aggregate on silver_val
python main.py --stages sft grpo --seeds 1       # subset of stages / seeds
python main.py --dev                             # also dev (needs data/reviewed/dev_reviewed.json)
python main.py --stages eval aggregate --final   # final run on the test set (test files added separately)
```
GRPO waits for the cost matrix approved by the pediatrician (`python src/process_reviews.py --p1 <filled p1 workbook> --costs-only` → `data/reviewed/cost_matrix.json`). Until then `main.py` skips it, unless you pass `--proposal-costs`.
Stages that already have output are skipped unless you pass `--force`. Each stage is a script in `src/`, and its docstring gives usage and options.
Outputs: `runs/{sft,grpo}/seed<n>/` (LoRA adapter + `stack.json` + `train_info.json`) and `results/<split>/` (predictions, metrics with bootstrap 95% CI, `summary.{json,csv}`, `comparisons.csv` with paired bootstrap differences between systems).

| Slow step | Estimate (one 24 GB GPU) |
|---|---|
| SFT, per seed | ~15 min (estimate) |
| GRPO, per seed | ~1.5–3 h (estimate) |
| Evaluation, per system per split | ~2–5 min |

Estimates are updated after the first GPU run (`TIMES` in `main.py`).

## Layout
- `src/triage_task.py`: prompt, target format, output parser and data loading, shared by all systems
- `src/reward.py`, `src/metrics.py`: GRPO reward and evaluation metrics (unit-tested in `tests/`)
- `src/train_sft.py`, `src/train_grpo.py`, `src/evaluate.py`, `src/aggregate.py`, `src/make_dev_split.py`, `src/modeling.py`: training and evaluation
- `src/make_train_plan.py` → `generate_train.py` → `validate_train.py` → `leakage_check.py`: synthetic training data (`data/train/`)
- `src/guide.py` → `guidelines/`: annotation guide v0.1 (Dutch) with archived sources
- `src/build_workbooks.py`, `src/process_reviews.py`: pediatrician review workbooks and their processing
- `data/train/train_final.jsonl`: 1038 accepted training vignettes; `data/dev_metadata.json`: 50 dev cases
- `CLAUDE.md`: project brief and current status

## Not in this repository
The test set and everything derived from it (vignettes, review workbooks, personas, leakage reports, test results) is excluded on purpose (see `.gitignore`). It is handed over separately for the final run only. Also excluded: `data/train_personas.jsonl` (1.9 GB, regenerate with `src/split_personas.py` from `nvidia/Nemotron-Personas-Belgium`) and `runs/`.
