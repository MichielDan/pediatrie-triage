# Full training run, silver_val (8–9/12/2026; post-hoc GRPO variant 9/12/2026)

Qwen/Qwen3.5-0.8B, SFT-LoRA (3 epochs) → GRPO from SFT (1 epoch), 3 seeds, plus zero-shot base and the Qwen3-8B 4-bit
zero-shot reference. Trained on Kaggle T4 (fp16), two notebooks with one job per GPU (`kaggle_run/kaggle_tool.py`,
notebooks `pediatrie-triage-run-a` = seeds 1+2, `-b` = seed 3 + baselines; raw output in `kaggle_runs/20261209-0205-a`
and `kaggle_runs/20261209-0158-b`). All runs and all scores use the pediatrician-approved cost matrix
(`data/reviewed/cost_matrix.json`, recorded as `cost_source` in every metrics file and GRPO `train_info.json`).

Split: silver_val, 103 cases (U1 22, U2 21, U3 20, U4 20, U5 20). Labels are **silver** (same LLM labeler as the
training data), so SFT scores partly measure how well a model copies that labeler. Not the gold test set.

Source files (all numbers below come from these): `*.metrics.json` (per system, with 95% bootstrap CIs),
`summary.csv` / `summary.json` (mean ± sd over seeds), `comparisons.csv` (paired case-level bootstrap over all seeds),
`grpo_training_signal.json`, `grpo_v2_1ep_training_signal.json`, `grpo_v2_training_signal.json` (GRPO reward curves
from `runs/<name>/seed*/live.jsonl` plus per-group numbers from the saved completions; written by
`src/training_signal.py`. On 9/12 `sampled_groups` was added to the main run's file; its other fields are unchanged).

A post-hoc GRPO variant (v2), trained on 9/12/2026 after these results were seen, is reported in its own section below.
The original GRPO stays the primary result.

## Per system

| System | Acc | κw | Macro-F1 | Mean cost ↓ | U1–U2 under-triage ↓ | Under-triage | Over-triage | Alarm F1 | JSON |
|---|---|---|---|---|---|---|---|---|---|
| zeroshot (0.8B) | 0.252 | 0.196 | 0.150 | 21.50 | 0.977 | 0.408 | 0.340 | 0.160 | 0.835 |
| ref8b4bit (Qwen3-8B 4-bit) | 0.505 | 0.663 | 0.448 | 4.42 | 0.140 | 0.058 | 0.437 | 0.561 | 1.000 |
| sft_s1 | 0.777 | 0.864 | 0.772 | 2.57 | 0.093 | 0.068 | 0.155 | 0.761 | 1.000 |
| sft_s2 | 0.806 | 0.874 | 0.801 | 2.96 | 0.116 | 0.078 | 0.117 | 0.738 | 1.000 |
| sft_s3 | 0.825 | 0.886 | 0.822 | 3.01 | 0.116 | 0.087 | 0.087 | 0.765 | 1.000 |
| grpo_s1 | 0.689 | 0.807 | 0.682 | 2.82 | 0.070 | 0.058 | 0.252 | 0.708 | 1.000 |
| grpo_s2 | 0.806 | 0.876 | 0.797 | 2.96 | 0.116 | 0.087 | 0.107 | 0.741 | 1.000 |
| grpo_s3 | 0.777 | 0.850 | 0.772 | 5.63 | 0.186 | 0.194 | 0.029 | 0.776 | 1.000 |
| **sft (mean ± sd, 3 seeds)** | 0.803 ± 0.024 | 0.875 ± 0.011 | 0.798 ± 0.025 | 2.85 ± 0.24 | 0.108 ± 0.013 | 0.078 ± 0.010 | 0.120 ± 0.034 | 0.755 ± 0.014 | 1.000 |
| **grpo (mean ± sd, 3 seeds)** | 0.757 ± 0.061 | 0.844 ± 0.035 | 0.750 ± 0.061 | 3.80 ± 1.59 | 0.124 ± 0.059 | 0.113 ± 0.072 | 0.129 ± 0.113 | 0.742 ± 0.034 | 1.000 |

U1–U2 under-triage is out of 43 gold U1–U2 cases (0.093 = 4, 0.116 = 5, 0.070 = 3, 0.186 = 8).

## Paired comparisons (all seeds pooled, `comparisons.csv`)

| Comparison | Mean cost | U1–U2 under-triage | Over-triage | κw | Accuracy |
|---|---|---|---|---|---|
| SFT − zero-shot | −18.66 [−23.32, −14.01] | −0.868 [−0.959, −0.761] (rel. −89%) | −0.220 | +0.679 | +0.550 |
| GRPO − SFT | **+0.95 [+0.23, +1.78]**, p = 0.004 | +0.016 [−0.019, +0.052], p = 0.52 (rel. +14%) | +0.010 [−0.023, +0.042] | −0.031 [−0.063, −0.004] | −0.045 [−0.091, −0.003] |

**Plan checks:**
- **SFT vs zero-shot (κw difference > 0):** passed.
- **GRPO vs SFT:** failed. The plan asks that GRPO lower U1–U2 under-triage, with a CI entirely below 0 and a relative change of at most −1/3; GRPO did neither (+14%, CI includes 0). GRPO is also significantly worse on mean cost, κw and accuracy.

## GRPO per seed

GRPO does not behave the same way across seeds:
- **Seed 1** moved toward over-triage, the direction the cost matrix rewards. Under-triage fell (U1–U2: 4 → 3 of 43), but over-triage rose from 0.155 to 0.252 and accuracy fell.
- **Seed 2** stayed almost identical to SFT.
- **Seed 3** moved the opposite way. Under-triage rose from 0.087 to 0.194 (U1–U2: 5 → 8 of 43), and mean cost almost doubled.

## Why GRPO had little to learn from (`grpo_training_signal.json`)

- **The SFT model already fits the training labels.** The cost reward on training prompts is near its maximum of 0 from the first logged step: the mean over the run is −0.033, −0.025 and −0.030 for seeds 1, 2 and 3, and it doesn't improve during GRPO.
- **More and more groups give no learning signal.** These are groups where all 8 answers to a prompt score the same. Their share rises from 0.13 / 0.05 / 0.30 at step 5 to 0.57 / 0.64 / 0.64 at the end (seeds 1 / 2 / 3).
- **What variation remains comes mostly from the alarm-symptom reward**, whose sd is about 0.2 per step against about 0.05 for the cost reward. So GRPO mostly optimises alarm codes, and the urgency decision drifts.
- **Nothing anchors the model to SFT** (`--beta 0.0`, no KL penalty). Settings were the plan defaults: lr 2e-5, 8 answers per prompt, temperature 1.0, reward weights cost 1.0, alarm 0.25, format 0.25.

## Post-hoc variant: GRPO v2 (9–10/12/2026)

**Status:** post-hoc. The team chose this variant after seeing the results above, and silver_val is used both to
choose it and to judge it. Only the gold test set can give a clean verdict (see "Still open").

**What changed:**
- **KL anchor:** `--beta 0.04`, i.e. a penalty for drifting away from the start model.
- **Advantage scaling:** `--scale-rewards batch` instead of per prompt group, so groups that differ only in the small alarm reward get small updates.
- **Unchanged:** reward, cost matrix and all other settings.
- **Two versions, 3 seeds each:**
  - `grpo_v2_1ep` starts from a 1-epoch SFT (`sft_1ep`, otherwise the same SFT settings), so the start model still gets urgency wrong on part of the training prompts.
  - `grpo_v2` (the ablation) starts from the same 3-epoch `sft` adapters as the main GRPO, with the same seeds. Only beta and the scaling differ from the main GRPO.
- **Raw output:**
  - `kaggle_runs/20261209-2208-c`: grpo_v2_1ep seeds 1+2.
  - `kaggle_runs/20261209-2155-d`: grpo_v2_1ep seed 3 and grpo_v2 seed 1.
  - `kaggle_runs/20261210-0334-e`: grpo_v2 seeds 2+3, run on 10/12 after the seed-1 results.
- **Verified:** every `train_info.json` records `cost_source` = `data/reviewed/cost_matrix.json`, beta 0.04 and scale_rewards batch.

### Per system

| System | Acc | κw | Macro-F1 | Mean cost ↓ | U1–U2 under-triage ↓ | Under-triage | Over-triage | Alarm F1 |
|---|---|---|---|---|---|---|---|---|
| sft_1ep_s1 | 0.796 | 0.869 | 0.792 | 2.72 | 0.093 (4) | 0.068 | 0.136 | 0.662 |
| grpo_v2_1ep_s1 | 0.592 | 0.748 | 0.540 | 3.20 | 0.023 (1) | 0.078 | 0.330 | 0.671 |
| sft_1ep_s2 | 0.728 | 0.831 | 0.713 | 4.27 | 0.163 (7) | 0.136 | 0.136 | 0.644 |
| grpo_v2_1ep_s2 | 0.621 | 0.759 | 0.550 | 4.37 | 0.093 (4) | 0.136 | 0.243 | 0.671 |
| sft_1ep_s3 | 0.748 | 0.834 | 0.737 | 5.10 | 0.209 (9) | 0.155 | 0.097 | 0.649 |
| grpo_v2_1ep_s3 | 0.709 | 0.813 | 0.693 | 3.06 | 0.093 (4) | 0.068 | 0.223 | 0.669 |
| grpo_v2_s1 (from sft_s1: 2.57, 4) | 0.718 | 0.831 | 0.711 | 2.38 | 0.047 (2) | 0.058 | 0.223 | 0.693 |
| grpo_v2_s2 (from sft_s2: 2.96, 5) | 0.728 | 0.833 | 0.725 | 2.28 | 0.070 (3) | 0.039 | 0.233 | 0.776 |
| grpo_v2_s3 (from sft_s3: 3.01, 5) | 0.786 | 0.867 | 0.784 | 2.86 | 0.116 (5) | 0.078 | 0.136 | 0.765 |
| **sft_1ep (mean ± sd)** | 0.757 ± 0.035 | 0.845 ± 0.021 | 0.747 ± 0.041 | 4.03 ± 1.21 | 0.155 ± 0.059 | 0.120 ± 0.046 | 0.123 ± 0.022 | 0.652 ± 0.009 |
| **grpo_v2_1ep (mean ± sd)** | 0.641 ± 0.061 | 0.773 ± 0.035 | 0.594 ± 0.085 | 3.54 ± 0.72 | 0.070 ± 0.040 | 0.094 ± 0.037 | 0.265 ± 0.057 | 0.670 ± 0.001 |
| **grpo_v2 (mean ± sd)** | 0.744 ± 0.037 | 0.844 ± 0.020 | 0.740 ± 0.039 | 2.51 ± 0.31 | 0.078 ± 0.036 | 0.058 ± 0.019 | 0.197 ± 0.054 | 0.745 ± 0.045 |

The number in brackets is how many of the 43 gold U1–U2 cases were triaged too low. JSON validity is 1.000 everywhere.
For reference, the main runs (mean ± sd): sft 2.85 ± 0.24 mean cost, 0.108 U1–U2, 0.120 over-triage, κw 0.875;
grpo 3.80 ± 1.59, 0.124, 0.129, κw 0.844. Main grpo per seed: mean cost 2.82 / 2.96 / 5.63, U1–U2 misses 3 / 5 / 8.

### Paired comparisons (`comparisons.csv`, all seeds pooled)

| Comparison | Mean cost | U1–U2 under-triage | Over-triage | κw | Accuracy |
|---|---|---|---|---|---|
| grpo_v2_1ep − sft_1ep (own start model) | −0.49 [−1.83, +0.68], p = 0.44 | **−0.085 [−0.163, −0.018], p = 0.012 (rel. −55% [−80%, −21%])** | +0.142 [+0.094, +0.197] | −0.072 [−0.116, −0.029] | −0.117 [−0.181, −0.055] |
| grpo_v2_1ep − sft (3-epoch SFT) | +0.70 [−0.42, +1.73], p = 0.24 | −0.039 [−0.111, +0.021], p = 0.24 (rel. −36%) | +0.146 [+0.087, +0.214] | −0.102 [−0.153, −0.058] | −0.162 [−0.233, −0.094] |
| grpo_v2_1ep − grpo | −0.26 [−1.41, +0.78], p = 0.63 | −0.054 [−0.116, 0.000], p = 0.07 (rel. −44%) | +0.136 [+0.087, +0.185] | −0.071 [−0.111, −0.034] | −0.117 [−0.172, −0.062] |
| sft_1ep − sft (2 fewer SFT epochs) | **+1.18 [+0.37, +2.14], p = 0.004** | +0.047 [−0.007, +0.111], p = 0.10 (rel. +43%) | +0.003 [−0.026, +0.039] | −0.030 [−0.059, −0.004] | −0.045 [−0.087, −0.007] |
| grpo_v2 − sft (ablation vs its start models) | −0.34 [−1.15, +0.39], p = 0.42 | −0.031 [−0.078, +0.008], p = 0.20 (rel. −29% [−60%, +13%]) | +0.078 [+0.039, +0.126] | −0.031 [−0.065, −0.003] | −0.058 [−0.110, −0.013] |
| grpo_v2 − grpo (beta + batch scaling, same start) | **−1.29 [−2.27, −0.47], p < 0.002 (0 of 1000 resamples)** | **−0.047 [−0.093, −0.014], p = 0.01 (rel. −38% [−75%, −13%])** | +0.068 [+0.036, +0.107] | −0.001 [−0.032, +0.030] | −0.013 [−0.062, +0.036] |

`comparisons.csv` also keeps the seed-1-only rows (grpo_v2_s1 − sft_s1, grpo_v2_s1 − grpo_s1) written before seeds 2 and 3
existed. Neither showed a significant difference.

### What this shows: grpo_v2_1ep (1-epoch start)

- **Against its own start model, grpo_v2_1ep meets the plan check.** U1–U2 under-triage falls by 55%, with a CI entirely below 0. The plan asks for a CI below 0 and a relative change of at most −1/3.
- **The start model was deliberately weakened.** Two fewer SFT epochs already make mean cost significantly worse (+1.18). Adding the two epochs back lowers mean cost more than GRPO does from the same start (−1.18 vs −0.49, n.s.).
- **Against the real (3-epoch) SFT, grpo_v2_1ep is not better.**
  - U1–U2 under-triage and mean cost: no significant difference.
  - κw and accuracy: significantly worse.
- **Plan verdict:** grpo_v2_1ep meets the plan check against its own start model, but it does not beat the best SFT.
- **Unlike the main GRPO, the direction is the same in all 3 seeds.**
  - U1–U2 misses fall: 4 → 1, 7 → 4, 9 → 4 of 43.
  - Over-triage rises: 0.14 → 0.33, 0.14 → 0.24, 0.10 → 0.22.
  - The model moves toward more urgent levels, which is what the asymmetric cost matrix rewards.
- **Mean cost is not consistent across seeds.**
  - It rose in seeds 1 and 2 (2.72 → 3.20, 4.27 → 4.37) and fell only in seed 3 (5.10 → 3.06).
  - The pooled mean-cost gain comes from seed 3 alone.
- **Seeds 1 and 2 shift strongly toward more urgent levels.** Their macro-F1 drops to 0.54–0.55: the model is not just slightly more cautious than SFT. Alarm F1 rises a little (0.65 → 0.67).

### What this shows: grpo_v2 (ablation, 3-epoch start)

- **It is a clean comparison with the main GRPO.** Start adapters, seeds, reward and data are all the same. Only `--beta 0.04` and `--scale-rewards batch` differ.
- **Beta + batch scaling make GRPO significantly better than the main GRPO**, with no loss in κw or accuracy.
  - Mean cost −1.29 [−2.27, −0.47].
  - U1–U2 under-triage −38%, with a CI entirely below 0.
  - It is lower in every seed: mean cost 2.82 → 2.38, 2.96 → 2.28, 5.63 → 2.86; U1–U2 misses 3 → 2, 5 → 3, 8 → 5.
  - The main GRPO's seed-3 drift is gone: mean-cost sd over seeds is 0.31 against 1.59.
- **Against SFT, the direction is right but not significant.**
  - Mean cost is lower in every seed (2.57 → 2.38, 2.96 → 2.28, 3.01 → 2.86), but pooled −0.34 [−1.15, +0.39].
  - U1–U2 misses: 4 → 2, 5 → 3, 5 → 5. That is −29% with the CI including 0, so the plan check is **not met** (it needs a CI below 0 and at most −1/3).
  - The price: over-triage rises in every seed (+0.078, significant) and κw falls slightly (−0.031, significant).
- **Overall:** grpo_v2 is the best GRPO in this project. It is the only version that lowers mean cost against SFT in every seed. It does not significantly beat SFT on silver_val.

### Training signal (`grpo_v2_1ep_training_signal.json`, `grpo_v2_training_signal.json`)

| Run | Cost reward, mean over run | Sampled groups where urgency differs (`frac_cost_varies`) | Sampled groups with no signal (`frac_zero_sd_total`) | KL at end |
|---|---|---|---|---|
| grpo (main), seeds 1/2/3 | −0.033 / −0.025 / −0.030 | 0.27 / 0.29 / 0.17 | 0.52 / 0.31 / 0.56 | — (beta 0) |
| grpo_v2_1ep, seeds 1/2/3 | −0.051 / −0.052 / −0.051 | 0.48 / 0.38 / 0.56 | 0.27 / 0.31 / 0.21 | 0.032 / 0.024 / 0.042 |
| grpo_v2 (ablation), seeds 1/2/3 | −0.024 / −0.024 / −0.024 | 0.27 / 0.29 / 0.29 | 0.58 / 0.29 / 0.44 | 0.029 / 0.023 / 0.029 |

- **How these numbers were computed:**
  - The sampled-group numbers come from the completions TRL saved at every logged step: 2 prompts × 8 answers, so 48 groups per run.
  - They are comparable across runs.
  - TRL's own `frac_reward_zero_std` is not. With batch scaling it checks the whole batch's sd, so the v2 values (0.0 at start and end) cannot be set next to the main run's 0.57–0.64.
- **Starting from 1-epoch SFT left a real urgency signal.**
  - The cost reward starts lower (−0.10 / −0.08 / −0.11 at step 5) and improves (−0.04 / −0.06 / −0.06 at the end).
  - In about half of the sampled groups the 8 answers disagree on urgency.
- **The start model sets how much urgency signal there is; beta and batch scaling set what GRPO does with it.**
  - The ablation sees about as much urgency signal as the main GRPO (0.27–0.29 against 0.17–0.29), yet it ends significantly better and stable across seeds.
  - So the KL anchor (KL at the end ≈ 0.02–0.03) and batch scaling seem to stop the drift: updates are no longer driven by alarm-only differences.
  - This corrects the 9/12 reading based on seed 1 alone ("the start model matters more"), which seeds 2 and 3 did not confirm.
  - Caveat: 48 sampled groups per run, and the two parts (beta, batch scaling) were not separated.

## Times (Kaggle T4, two jobs per machine)

| Stage | Time |
|---|---|
| SFT + eval, per seed | 57–59 min |
| GRPO + eval, per seed | 3 h 45 – 3 h 58 |
| Zero-shot + 8B reference eval | 12 min |
| One seed, total | ~4 h 50 |
| v2: 1-epoch SFT + eval, per seed | 24–27 min |
| v2: GRPO (beta 0.04) + eval, per seed | 4 h 25 – 4 h 40 (the KL term adds a forward pass of the reference model) |

The first v2 notebooks (c, d) waited about 3.7 h in Kaggle's queue before starting (not billed); notebook e started at
once. Kaggle GPU quota after all runs: 4.82 h of 30 h left, next reset 12/12/2026 00:00 UTC (after the deadline).

## Still open

- **Test-set (gold) evaluation.** This needs the adjudicated gold labels (pediatrician 2 plus adjudication). It is eval-only on the saved adapters in `runs/`. Plan, fixed before any gold label exists:
  - **Primary:** grpo vs sft, the plan check. Also zero-shot and the 8B reference.
  - **Secondary, labelled post-hoc:** grpo_v2_1ep vs sft_1ep and vs sft; grpo_v2 vs sft and vs grpo.
  - All saved adapters are evaluated: sft, grpo, sft_1ep, grpo_v2_1ep and grpo_v2, 3 seeds each.
- **No more training this round.** Ablation seeds 2 and 3 are done (10/12, notebook e). The 4.82 h of quota left is kept for the test eval.
- **Future work:**
  - Separate beta from batch scaling.
  - GRPO on prompts SFT never saw.
