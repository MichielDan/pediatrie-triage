# Pediatric triage (NL): zero-shot vs SFT-LoRA vs SFT+GRPO

Course project for Advanced NLP (KU Leuven), team Michiel Daneels + Lars Lagauw.
A Dutch/Flemish parent's message about a sick child goes in. The model returns JSON with urgency **U1–U5**, alarm symptoms (codes A01–A23) and a short rationale.
Base model: Qwen3.5-0.8B (the plan said Qwen3-1.7B). GRPO uses an asymmetric reward: −cost matrix (under-triage of U1–U2 is penalized heavily) + alarm-symptom bonus + valid-JSON reward.

> Research material only. NOT a medical device. Training data is synthetic and has silver (LLM) labels. The test set has pediatrician gold labels and is not in this repository.

## Release
- Model (v1.0.2): [Michiel1/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO](https://huggingface.co/Michiel1/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO) (grpo_v2 seed 2, chosen on dev cost; SFT seed 2 adapter for comparison). Its card has the test results; the repo also has a Colab/Kaggle demo notebook. The name starts with "Llama" because the Llama 3.3 license requires it for models trained on Llama outputs (our silver labels).
- Dataset (v1.1): [Michiel1/pediatrie-triage-nl](https://huggingface.co/datasets/Michiel1/pediatrie-triage-nl) (gated; config `train` = 935/103 silver, config `eval` = dev 50 + test 200 with pediatrician-1 gold). Pediatrician 2 rated 25 of the 50 blind test cases: linear weighted κ 0.69 [0.51, 0.82] (`src/process_reviews.py`); their labels are not released.
- Demo: [larslagauw110100/pediatrie-triage-demo](https://huggingface.co/spaces/larslagauw110100/pediatrie-triage-demo), a free static Space: the model runs in the visitor's browser with Transformers.js on WebGPU (recent Chrome or Edge on a computer; the page says so when WebGPU is missing). It loads [larslagauw110100/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO-ONNX](https://huggingface.co/larslagauw110100/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO-ONNX), a 4-bit ONNX version of the model (on 5 dev cases, 4 of 5 urgencies equal to the evaluation run). Why static: Gradio Spaces on the free CPU need a paid PRO subscription. The Gradio app in `release/space_app.py` is written for a PRO Space but was not run.
- Benchmark issue: [EuroEval/EuroEval#2414](https://github.com/EuroEval/EuroEval/issues/2414), a proposal to add the dataset to EuroEval, with a link to this release.
- Built with `python src/build_release.py {dataset,model,space}`; cards and the Gradio app are in `release/`. The ONNX conversion and the static demo are in `release/onnx/` (see its README).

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

| Slow step | Measured on a Kaggle T4 (16 GB), Qwen3.5-0.8B |
|---|---|
| SFT, per seed (3 epochs, incl. eval) | ~1 h |
| GRPO, per seed (1 epoch, incl. eval) | ~3.8 h |
| Evaluation, per system | ~2 min on silver_val (103), ~4–5 min on test (200) |
| Zero-shot + Qwen3-8B 4-bit reference | ~12 min |
| Full run, 3 seeds (SFT + GRPO + baselines) | ~15 h GPU, so one seed per Kaggle session (12 h limit) |
| ONNX conversion for the demo (`release/onnx/`) | ~10 s on a laptop CPU |

The same numbers are in `TIMES` in `main.py`. On a Mac (M3 Pro, MPS) one SFT step took ~70 s, so training there is not practical.

## Layout
- `src/triage_task.py`: prompt, target format, output parser and data loading, shared by all systems
- `src/reward.py`, `src/metrics.py`: GRPO reward and evaluation metrics (unit-tested in `tests/`)
- `src/train_sft.py`, `src/train_grpo.py`, `src/evaluate.py`, `src/aggregate.py`, `src/make_dev_split.py`, `src/modeling.py`: training and evaluation
- `src/make_train_plan.py` → `generate_train.py` → `validate_train.py` → `leakage_check.py`: synthetic training data (`data/train/`)
- `src/guide.py` → `guidelines/`: annotation guide v0.1 (Dutch) with archived sources
- `src/build_workbooks.py`, `src/process_reviews.py`: pediatrician review workbooks and their processing
- `data/train/train_final.jsonl`: 1038 accepted training vignettes; `data/dev_metadata.json`: 50 dev cases
- `src/error_analysis.py`: errors of one system grouped by type, with examples; `src/training_signal.py`: GRPO training signal from the logs
- `src/build_release.py`: Hugging Face release (dataset, model, notebook, Space); `release/onnx/`: in-browser demo
- `src/split_personas.py`, `make_case_plan.py`, `assemble_cases.py`, `verify_package.py`: evaluation cases and the pediatrician package; `src/train_prompt.py`: prompts for the training data
- `src/build_train_check.py`, `process_train_check.py`: the team's hand check of 120 training rows (`data/train/handcheck_results.json`)
- `cli.py` (+ `src/{live_log,roadmap,guard,demo_run}.py`): terminal dashboard around `main.py` with live logs and a memory guard (macOS); `python cli.py --demo` shows it without training
- `kaggle_run/`: how the full run was done on Kaggle T4 GPUs (`kaggle_tool.py` pushes the notebooks and collects the results)
- `results/silver_val/`: all silver validation results and `report.md`
- `CLAUDE.md`: project brief and current status

## Not in this repository
The test set and everything derived from it (vignettes, review workbooks, personas, leakage reports, test predictions) is excluded on purpose (see `.gitignore`). The test cases with their gold labels are public in the gated Hugging Face dataset (v1.1), and the test results are in the model card. `main.py --final` reads the local files `data/test_metadata.json` and `data/reviewed/test_reviewed.json`, which are not in git. Also excluded: `data/train_personas.jsonl` (1.9 GB, regenerate with `src/split_personas.py` from `nvidia/Nemotron-Personas-Belgium`) and `runs/`.
