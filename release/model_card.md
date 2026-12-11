---
license: apache-2.0
language:
- nl
base_model: Qwen/Qwen3.5-0.8B
library_name: transformers
pipeline_tag: text-generation
datasets:
- Michiel1/pediatrie-triage-nl
tags:
- medical
- triage
- pediatrics
- dutch
- flemish
- grpo
- lora
- built-with-llama
---

# Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO (v1.0)

> **Research model. NOT a medical device.** Do not use it to decide whether a child needs care. In an emergency, call 112.
> The model was trained on synthetic data with LLM labels and makes serious errors (see [Results](#results)).

A small Dutch/Flemish triage model. The input is a parent's first written message about a sick child, plus the child's age.
The output is one JSON object:

```json
{"urgentie": "U2", "alarmsymptomen": ["A05"], "motivering": "Niet-wegdrukbare vlekjes bij koorts vragen snelle beoordeling."}
```

- **Urgency U1–U5** follows a project scale based on the Dutch Triage Standard (NTS): U1 life-threatening … U5 self-care advice.
- **Alarm codes A01–A23** come from the annotation guide v0.1 (included in the [dataset repo](https://huggingface.co/datasets/Michiel1/pediatrie-triage-nl)).

The name starts with "Llama" because the Llama 3.3 Community License requires it: the training labels were made with Llama-3.3-70B-Instruct.
The model itself is a fine-tune of **Qwen3.5-0.8B**, not of Llama.

Course project for Advanced NLP (KU Leuven, 2026), project type "better model". Team: Michiel Daneels and Lars Lagauw.

## What is in this repository

| Path | What |
|---|---|
| `/` (root) | Released model: Qwen3.5-0.8B + SFT-LoRA + GRPO-LoRA, merged, bf16 |
| `adapters/sft_seed2/` | SFT LoRA adapter, which is the start model of the GRPO run (for comparison) |
| `adapters/grpo_v2_seed2/` | GRPO LoRA adapter, applied on top of the merged SFT model |
| `triage_prompt.py` | The exact prompt used in training and evaluation, plus a JSON parser |
| `demo_pediatrie_triage.ipynb` | Interactive demo for Colab or Kaggle (see [Usage](#usage)) |
| `LLAMA_3.3_NOTICE.txt` | Llama 3.3 attribution |

## Usage

Tested with `transformers` 5.25 and `torch` 2.15. Always use the prompt from `triage_prompt.py`. The model has only seen that prompt, with thinking disabled.

```python
import importlib.util
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "Michiel1/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO"
spec = importlib.util.spec_from_file_location("triage_prompt", hf_hub_download(repo, "triage_prompt.py"))
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)

msgs = tp.messages("2 jaar", "Onze dochter heeft sinds vannacht 39,5 koorts en wil niet meer drinken. Ze is erg suf.")
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
enc = tok(prompt, return_tensors="pt")
out = model.generate(**enc, max_new_tokens=300, do_sample=False)
print(tp.parse(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)))
```

**Demo.** Try it in the browser at [larslagauw110100/pediatrie-triage-demo](https://huggingface.co/spaces/larslagauw110100/pediatrie-triage-demo), a free Space where a 4-bit ONNX version of this model ([larslagauw110100/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO-ONNX](https://huggingface.co/larslagauw110100/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO-ONNX)) runs on WebGPU (recent Chrome or Edge on a computer). The 4-bit answers can differ slightly from this model: 4 of 5 dev urgencies were equal.

Without WebGPU, use the full model: `demo_pediatrie_triage.ipynb` in this repository starts a small web app (Gradio) around it. Download it, open it in Colab (*Runtime > Change runtime type > T4 GPU*) or Kaggle (turn on *Internet*), and choose *Run all*. The last cell shows the app and a temporary public link. On CPU an answer takes about 2–3 minutes.

To use the adapters instead of the merged weights, load `Qwen/Qwen3.5-0.8B`. Then merge `adapters/sft_seed2` (`PeftModel.from_pretrained(...).merge_and_unload()`) and apply `adapters/grpo_v2_seed2` on top. For the SFT-only comparison, use `adapters/sft_seed2` alone.

## Training

| Step | Details |
|---|---|
| Data | 935 synthetic vignettes (train split of [the dataset](https://huggingface.co/datasets/Michiel1/pediatrie-triage-nl)). Messages written by Gemma-3-27B-it with Nemotron-Personas-Belgium personas. Labels by Llama-3.3-70B-Instruct (silver: kept only when the blind label matched the generation target). |
| SFT | LoRA r=16, α=32, dropout 0.05, all attention and MLP projections, 3 epochs, lr 2e-4, effective batch 16, seed 2 |
| GRPO | From the merged SFT model, new LoRA (r=16). Reward = −cost matrix (pediatrician-approved; under-triage of U1–U2 costs most) + 0.25 × alarm-code bonus + 0.25 × valid-JSON reward. 8 generations per prompt, 1 epoch, lr 2e-5, KL anchor β = 0.04, batch-level advantage scaling, seed 2. |
| Selection | Of 3 seeds, seed 2 had the lowest mean cost on the pediatrician-reviewed **dev** set. The test set was not used for any choice. |

Compute: Kaggle T4 GPUs. Measured on one T4: SFT about 1 h per seed and GRPO about 3.8 h per seed, both including evaluation (about 15 GPU hours for the full run with 3 seeds). Code and exact settings are in the [GitHub repository](https://github.com/MichielDan/pediatrie-triage), via `python main.py`, which also reproduces the numbers below.

**Note on the variant.** The planned GRPO run (β = 0, 3-epoch SFT start) did **not** beat SFT on the validation set. This model is a post-hoc variant ("grpo_v2", β = 0.04 + batch scaling). We report it as such: it was chosen after seeing validation results, before the test set was scored.

## Results

Test set: 149 Dutch/Flemish vignettes written separately from the training pipeline. Gold labels come from pediatrician 1 (AI-assisted review). The 50 blind cases are not included here: a second pediatrician rated only 25 of them and there is no adjudication. They are compared separately below. Mean cost uses the cost matrix (0 = correct, up to 100 = U1 predicted as U5). "U1–U2 under-triage" is the share of gold U1–U2 cases predicted as less urgent. Systems with 3 seeds show the mean over seeds.

| System | Accuracy | Weighted κ | Mean cost ↓ | U1–U2 under-triage ↓ | Over-triage | Alarm F1 |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B zero-shot | 0.21 | 0.06 | 23.2 | 1.00 | 0.38 | 0.09 |
| Qwen3-8B 4-bit zero-shot (reference) | 0.52 | 0.67 | 6.8 | 0.25 | 0.32 | 0.33 |
| SFT (3 seeds) | 0.58 | 0.68 | 8.8 | 0.34 | 0.21 | 0.46 |
| GRPO, planned (3 seeds) | 0.55 | 0.66 | 10.4 | 0.36 | 0.18 | 0.49 |
| **GRPO v2 (3 seeds)** | 0.56 | 0.66 | 7.6 | 0.27 | 0.27 | 0.48 |
| **This model (GRPO v2, seed 2)** | 0.54 | 0.64 | 7.3 | 0.25 | 0.32 | 0.46 |
| SFT seed 2 (`adapters/sft_seed2`) | 0.56 | 0.67 | 8.6 | 0.36 | 0.24 | 0.43 |

Paired bootstrap on test, GRPO v2 − SFT (3 seeds):
- Mean cost: −1.2 [95% CI −2.0, −0.5].
- U1–U2 under-triage: −0.07 [−0.11, −0.03], about 20% fewer.
- The price is more over-triage: +0.06.

All trained models are much weaker on clinician gold than on the silver validation set: SFT reaches κw 0.88 on silver against 0.68 on gold. **About one in four U1–U2 children is still triaged as less urgent.**

**Compared with two pediatricians.** Two pediatricians each labelled 25 blind test cases, without seeing an AI proposal. Both gave U1–U5 on 23 of them. On those 23 cases, the systems compare with each pediatrician as follows:

| Same 23 blind cases | Weighted κ | Exact | Within one level |
|---|---|---|---|
| Pediatrician 1 vs pediatrician 2 | 0.69 [0.51, 0.82] | 0.48 | 0.96 |
| GRPO v2, 3 seeds (this model is seed 2) vs pediatrician 1 / 2 | 0.55 / 0.45 | 0.51 / 0.38 | 0.84 / 0.74 |
| SFT (3 seeds) vs pediatrician 1 / 2 | 0.58 / 0.45 | 0.55 / 0.36 | 0.84 / 0.75 |
| Qwen3-8B 4-bit zero-shot vs pediatrician 1 / 2 | 0.67 / 0.52 | 0.52 / 0.22 | 1.00 / 0.96 |

- The urgency of a single message is hard to pin down: the two pediatricians chose the same level in only half of the cases.
- They were almost always within one level of each other. The model is more often two or more levels off, and that is where the dangerous errors are.
- With 23 cases, all of these numbers are rough. Computed with `src/blind_agreement.py`.

## Limitations

- **Not clinically validated, not a medical device.** Never use it for real triage.
- **Synthetic training data with silver labels.** A hand check of 120 training rows found the alarm codes correct in only 54%. The messages are LLM-written and can sound unnatural to clinicians.
- **Fixed alarm list (A01–A23).** The pediatrician noted missing signs: head-trauma criteria, new-onset diabetes signs, arterial bleeding and major trauma, large burns, bradypnoea. The model cannot output these.
- **Small model, small test set** (149 cases), gold from one pediatrician. The confidence intervals are wide.
- **Biggest errors** are in topics that are rare in training, such as intoxication and suicidality.
- **Covers only the first message.** The model never asks follow-up questions.

## License

- Model weights and adapters: Apache-2.0, as for the Qwen3.5 base model.
- Llama 3.3 terms: the training labels were generated with Llama 3.3, so the model name starts with "Llama" and the release is "Built with Llama". See `LLAMA_3.3_NOTICE.txt`.

## Citation

```
@misc{daneels2026pediatrietriage,
  title  = {Llama-pediatrie-triage: a small Dutch pediatric triage model trained with GRPO on an asymmetric reward},
  author = {Daneels, Michiel and Lagauw, Lars},
  year   = {2026},
  note   = {Course project Advanced NLP, KU Leuven. Version 1.0}
}
```
