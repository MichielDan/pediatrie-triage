---
license: cc-by-4.0
language:
- nl
pretty_name: Pediatrie-triage NL
size_categories:
- 1K<n<10K
task_categories:
- text-classification
- text-generation
tags:
- medical
- triage
- pediatrics
- dutch
- flemish
- synthetic
- built-with-llama
configs:
  - config_name: train
    data_files:
      - split: train
        path: train/train.jsonl
      - split: validation
        path: train/validation.jsonl
  - config_name: eval
    data_files:
      - split: dev
        path: eval/dev.jsonl
      - split: test
        path: eval/test.jsonl
extra_gated_prompt: >-
  This dataset contains an evaluation set with pediatrician gold labels. To keep it useful as a benchmark,
  do not train or tune on the `eval` config, and do not re-publish it in a form that web crawlers can read.
  The data is synthetic and for research only. It is not clinical advice.
extra_gated_fields:
  I will not train or tune on the eval config: checkbox
  I understand this is research data and not for clinical use: checkbox
---

# Pediatrie-triage NL (v1.1)

Dutch and Flemish messages from parents about a sick child, labelled for **triage urgency (U1–U5)** and **alarm symptoms (A01–A23)**.

- **Training set:** synthetic, with LLM labels.
- **Evaluation set:** written separately, with gold labels from pediatricians.

There is **no real patient data**: every message is LLM-written, and the caregivers come from synthetic personas.

> Research data. Not clinical advice and not a triage protocol. In an emergency, call 112.

Built for the course project Advanced NLP (KU Leuven, 2026) by Michiel Daneels and Lars Lagauw.
It is used to train and evaluate [Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO](https://huggingface.co/Michiel1/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO).
Code: [github.com/MichielDan/pediatrie-triage](https://github.com/MichielDan/pediatrie-triage).

## Configs and splits

| Config | Split | n | Labels |
|---|---|---|---|
| `train` | `train` | 935 | silver: Llama-3.3-70B-Instruct, kept only when the blind label matched the generation target |
| `train` | `validation` | 103 | silver (stratified 10% hold-out, seed 42) |
| `eval` | `dev` | 50 | pediatrician (AI-assisted review), 48 with a usable urgency |
| `eval` | `test` | 200 | pediatrician 1: 150 AI-assisted reviews + 50 blind independent labels |

```python
from datasets import load_dataset
train = load_dataset("Michiel1/pediatrie-triage-nl", "train")
evals = load_dataset("Michiel1/pediatrie-triage-nl", "eval")   # gated: accept the terms on the Hub first
```

**Test, blind cases.** The 50 blind cases were meant to be labelled independently by two pediatricians.
- Pediatrician 1 labelled all 50. `urgentie` holds that label (`gold_source` says which).
- Pediatrician 2 labelled 25 of them. The other 25 rows of the returned workbook were marked as an AI draft; we do not use them. Pediatrician 2's labels are not released.
- On the 25 double-rated cases: linear weighted κ = 0.69 [95% CI 0.51, 0.82] (n = 23 with U1–U5 from both), exact agreement 48%, within one level 96%. Pediatrician 2 was more often less urgent (9 cases) than more urgent (3).

In our model evaluation, only the 149 AI-assisted cases with a usable urgency were scored.

## Fields

Shared fields:

| Field | Meaning |
|---|---|
| `id` | `train-xxxx`, `DEV-xxx` or `TEST-xxx` |
| `leeftijd_kind` | child's age as shown to the annotator, e.g. "4 jaar" or "9 maanden" |
| `bericht` | the caregiver's first message (Dutch/Flemish, with spelling errors and dialect on purpose) |
| `urgentie` | `U1` life-threatening … `U5` self-care. Gold may also be "Niet betrouwbaar te bepalen" (not reliably decidable) or null. |
| `alarmsymptomen_aanwezig` | alarm codes the message clearly describes (A01–A23, see `guidelines/`); null = unknown or free text |
| `alarmsymptomen_afwezig` | alarm codes the message explicitly denies |
| `voldoende_informatie` | "Ja"/"Nee": is the message enough to decide? |
| `age_band`, `complaint_family`, `persona_uuid`, `style_targets` | generation metadata. `persona_uuid` points to [nvidia/Nemotron-Personas-Belgium](https://huggingface.co/datasets/nvidia/Nemotron-Personas-Belgium) |

Fields only in `train`:

| Field | Meaning |
|---|---|
| `motivering` | short rationale by the labelling LLM |
| `child_sex` | the child's sex |
| `generator`, `labeller` | the generating model and the labelling model |
| `label_type` | the type of label |

Fields only in `eval`:

| Field | Meaning |
|---|---|
| `gold_source` | which pediatrician and which kind of review produced the label |
| `review_status` | `Akkoord` (AI proposal accepted), `Aangepast` (corrected) or `blind` |
| `ai_voorstel_urgentie`, `ai_voorstel_alarmsymptomen` | the AI proposal the pediatrician saw. Empty for blind cases, which were labelled without seeing it. |
| `intended_urgency` | the urgency the message was written for (generation target, not gold) |
| `caregiver_relation`, `leeftijd_maanden` | the caregiver's relation to the child, and the age in months |

Also in the repo:
- `guidelines/handleiding_v0.1.{md,json}`: the annotation guide (scale, one example per level, alarm codes, sources).
- `cost_matrix.json`: the pediatrician-approved cost matrix used for the reward and the mean-cost metric.

## How it was made

**Training set (silver):**
1. A plan of 2220 slots, balanced over urgency, age band, complaint family, child sex, dialect, spelling-error level and health literacy. Personas come from Nemotron-Personas-Belgium (train personas only).
2. `google/gemma-3-27b-it` wrote only the message.
3. `meta-llama/Llama-3.3-70B-Instruct` labelled each message **blind to the target**: urgency, alarm codes and rationale.
4. Format checks, then a message was kept only if the blind label equalled the target: 1038 accepted, a **rejection rate of 53%**. A leakage check against the evaluation set excluded 0 cases.
5. A hand check of 120 rows (24 per level) by the team, who are not clinicians. Claude pre-filled each row, and a team member verified and signed it.

   | Check | Rate | 95% CI |
   |---|---|---|
   | Message usable | 93% | 87–97 |
   | Urgency consistent with the guide | 91% | 84–95 |
   | Rationale correct | 99% | — |
   | **Alarm codes correct** | **54%** | 45–63 |

   The labels stay silver.

**Evaluation set (gold):**
- 250 messages (200 test + 50 dev, 40 per intended level in test) were written separately from the training pipeline. They were written by Claude Opus 5.5 in an interactive session, from a seeded case plan with held-out personas.
- For each case, an AI proposal (urgency, codes, follow-up question) was made.
- Test review:
  - 150 cases: pediatrician 1 accepted or corrected the proposal (141 accepted, 9 corrected).
  - 50 cases: both pediatricians labelled them **blind**, without seeing the proposal.
- The pediatricians also approved the cost matrix. Pediatrician 1 changed U2→U5 from 80 to 90 and U3→U5 from 40 to 70.
- Dev: AI-assisted review (46 accepted, 4 corrected).
- Pediatrician free-text comments are **not** released.

## Intended use

- Training and evaluating Dutch/Flemish triage or classification models for research and teaching.
- Studying the gap between silver and gold labels.

**Out of scope:**
- Real triage or clinical decisions.
- Training on the `eval` config.

## Limitations and biases

- **Messages are written by LLMs.** A pediatrician found many spelling errors and odd sentences. The spelling noise was intended (45% of cases have some or many errors, 70% Flemish or tussentaal), but realism is limited.
- **Training labels are noisy.** The alarm codes are especially unreliable (54% correct in the hand check). Known shortcuts:
  - An explicit "geen" occurs in 50% of U1 messages and 83% of U5.
  - A "?" occurs in 24% of U5 messages, against ≤9% at the other levels.
- **The alarm list A01–A23 is incomplete.** Missing are:
  - head-trauma criteria;
  - signs of new-onset diabetes;
  - arterial bleeding and major trauma;
  - large burns;
  - bradypnoea;
  - reduced coping capacity of the caregiver.
- **The gold labels come from one pediatrician**, and they reflect a Flemish out-of-hours GP setting. A second pediatrician double-rated only 25 cases (κw 0.69), so the agreement estimate is rough.
- **The urgency scale** is a project scale derived from NTS. It is not an official protocol.

## License and terms

- **CC BY 4.0** for our contributions: plan, prompts, labels, reviews and guide.
- **Messages:**
  - Training messages were generated with Gemma 3 (Gemma Terms of Use).
  - Evaluation messages were written with Claude.
- **Silver labels and rationales** were generated with Llama 3.3. The release is "Built with Llama", and a model trained on these labels must have a name that starts with "Llama". See `LLAMA_3.3_NOTICE.txt`.
- **Personas:** nvidia/Nemotron-Personas-Belgium (CC BY 4.0).

## Citation

```
@misc{daneels2026pediatrietriagedata,
  title  = {Pediatrie-triage NL: synthetic Dutch pediatric triage messages with pediatrician gold labels},
  author = {Daneels, Michiel and Lagauw, Lars},
  year   = {2026},
  note   = {Course project Advanced NLP, KU Leuven. Version 1.1}
}
```
