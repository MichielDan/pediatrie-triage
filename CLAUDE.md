# Pediatric triage (NL) — project brief

Read this before any task in this folder. Subagents: this file + your task is enough context; do not read the PDFs unless told to.

## Project in 5 lines
- Course: Advanced NLP (KU Leuven, Delobelle), project type **"beter model"**. Team: Michiel Daneels + Lars Lagauw. Target 12★.
- Task: Dutch/Flemish parent's description of a sick child → urgency **U1–U5** + alarm symptoms + short rationale, as JSON.
- Model: Qwen3-1.7B. Compare zero-shot vs SFT-LoRA vs SFT+GRPO (only the training signal changes). Reference: ≤8B 4-bit zero-shot.
- GRPO reward: −cost matrix (under-triage of U1–U2 penalized heavily) + alarm-symptom bonus + valid-JSON reward.
- Data: synthetic training vignettes (open LLM + Nemotron-Personas-Belgium). Test set written **separately** from the training pipeline, gold labels by pediatricians. No real patient data.

Sources: `Triage_Pediatrie-2.pdf` (1-page plan), `slides_nl.pdf` (course brief).

## Deadlines
- Fri 11/12/2026 20:00: deliverables (HF links, `NLP-slides-team<n>.pdf`, code: one main script + README + time estimates for slow steps).
- 14–18/12: 20-minute presentation; each member presents a part and gets questions on every part.

## Building blocks (★) and "done when"
| # | Block | ★ | Done when |
|---|---|---|---|
| 1 | Guidelines + pilot | 1 | scale + example per label, pilot 30 vignettes, Cohen's κ, revised guidelines |
| 2 | Synthetic data | 1 | ≥1000 train vignettes, ≥100 hand-checked, rejection rate |
| 3 | New annotations | 2 | ≥200 test vignettes, gold by pediatricians, ≥50 double-annotated, κ |
| 4 | RL (GRPO) | 3 | LoRA model trained with GRPO on asymmetric reward, compared to SFT |
| 5 | Baseline + uncertainty | 1 | zero-shot, SFT, GRPO on same test set, bootstrap CI, 3 seeds |
| 6 | Error analysis | 2 | ≥50 errors grouped by type, discussed with pediatrician |
| 7 | Release model | 1 | HF + model card + usage example + disclaimer |
| 8 | Release dataset | 1 | vignettes + gold on HF (CC BY 4.0) + dataset card |
Fallback if RL fails: SFT-LoRA (2★) instead of block 4.

## Current phase (update this section when it changes)
- **Status as of 2/12/2026:** candidate annotation package built and verified (`data/verification_report.json`, all checks pass). NOT clinically validated.
  - 200 test (`TEST-001..200`, 40/intended level) + 50 dev (`DEV-001..050`); 50 blind shared test cases (10/level); 150 AI-assisted.
  - Workbooks in `review/` (`triage_pediater_1.xlsx`, `triage_pediater_2.xlsx`, `dev_pediater.xlsx`) + Dutch `review/README.md`.
  - Guide v0.1: `guidelines/handleiding_v0.1.{md,json}` (source: `src/guide.py`), alarm codes A01–A23; sources archived in `guidelines/bronnen/`.
  - **Workbooks sent to the 2 pediatricians on 2/12/2026**; hashes of the files in `review/` recorded in `data/review_dispatch.json`.
- **6/12/2026: pediatrician 1 returned** `review/ingevuld/triage_pediater_1.xlsx`: 50/50 blind, 149/150 AI-assisted (141 Akkoord, 8 Aangepast, 1 empty). Cost matrix 'Aanpassen' (U2→U5 80→90, U3→U5 40→70) → `data/reviewed/cost_matrix.json` written, so GRPO can run. `Beoordeling_handleiding` and the one empty AI-assisted verdict were filled in by the user on 6/12/2026 from her verbal verdict: guide 'Aanpassen' (corrections only verbal, see below; the correction column is empty), and the missing case 'Aangepast' with correction voldoende_informatie = 'Nee' (her meaning: not enough information; her comment lists the follow-up questions); urgency stays at the AI proposal (U1). She won't change anything further: the file is final. Her verbal feedback on guide v0.1 (user's notes; keep test details out of this file): A19 head injury needs criteria (a fall of about 1 m under age 1 is already too high; hematoma location matters); new-onset diabetes signs (polyuria/polydipsia, secondary enuresis) are missing and the guide links no urgency to them; arterial bleeding / severe trauma is missing (U1/U2). Her free-text 'missing alarm' notes also mention large burn surface, bradypnea and reduced maternal coping capacity. These are gaps in the fixed A01–A23 list: report them as a limitation (codes outside the list can't be predicted or scored) and as guide v0.2 input. She also found many spelling errors (dt-fouten) and odd sentences. Spelling noise was intended (`make_case_plan.py`: 45% of cases with some/many spelling errors, 70% Vlaams/tussentaal), but report her perception as a realism limitation.
- **Next task:** wait for returned files (→ `review/ingevuld/`, never overwrite the originals in `review/`); then run `src/process_reviews.py` (κ only once all blind ratings are in), then adjudication → `data/adjudication.json`.
- **Training data (block 2), 2/12/2026:** pipeline `make_train_plan.py` (1500 slots + top-ups via `--topup`, train personas only, balanced child sex) → `generate_train.py` (stage gen: `google/gemma-3-27b-it` writes only the message, `train-gen-v4` for train-0001..1500, `train-gen-v5` for top-up 1501..2220; stage label: `meta-llama/Llama-3.3-70B-Instruct` blind to target, `train-label-v2` for ALL slots; provider `deepinfra`) → `validate_train.py` (format rules + keep only if blind label == target) → `leakage_check.py --candidates data/train/train_vignettes.jsonl --text-field bericht --id-field train_id --write-clean data/train/train_final.jsonl` → hand-check `review/train_handcontrole.xlsx` (120 = 24/level, `build_train_check.py`).
  - Result: 2220 generated, **1038 accepted** (U1 224, U2 214, U3 203, U4 197, U5 200), rejection rate 53% (`data/train/validation_report.json`, incl. target×label table + shortcut stats); leakage 0 excluded (`data/leakage_train_check.json`). Labels = silver (LLM), not clinician-reviewed. Pilots/old label versions in `data/train/pilot/`.
  - Known cues: explicit 'geen' rises U1 50% → U5 83%; '?' in U5 24% vs ≤9% elsewhere. Mention as limitation / consider in error analysis.
  - Next: team fills `review/train_handcontrole.xlsx` (put filled copy in `review/ingevuld/`), then `python src/process_train_check.py` → `data/train/handcheck_results.json`.
  - 3/12/2026: Claude pre-filled all 120 rows in `review/ingevuld/train_handcontrole.xlsx` (62 rows changed, notes prefixed `[Claude]`, extra column `voorcontrole_claude`; `beoordelaar` left empty). Team verifies each row and signs with initials; only signed rows count. Report it as "AI pre-check, human-verified". ✅ Verified in person by the team 3/12/2026 (MD rows 1–60, LL rows 61–120, sheet order), verdicts unchanged; file force-added to git. Results in `data/train/handcheck_results.json`: 120/120 checked, usable 93.3% [87.4–96.6], codes OK 54.2% [45.3–62.8], rationale OK 99.2%, urgency consistent 90.8% [84.3–94.8], all OK 48.3%; 11 ids for the pediatrician. Decided 3/12/2026: keep the original silver alarm codes (Lars was already training on them); do not re-propose relabelling. Report the code noise (54% of sampled rows correct) as a limitation, especially for alarm F1. Main findings: A05 coded without a glass test, A16/A17/A10 coded without textual support, A02 for wheeze/fast breathing (= A03), afwezig codes not denied, 7 age-implausible messages (infants playing/eating solids), and U3 + A18 rows vs guide note "hevige pijn meestal U2".
- **Next tasks (decided 2/12/2026, in this order):**
  1. ✅ DONE 2/12/2026 — `main.py` + `src/{triage_task,reward,metrics,make_dev_split,modeling,train_sft,train_grpo,evaluate,aggregate}.py`, `tests/` (15 pass). Split in `data/train/sft_split.json`. Smoke-tested end-to-end on CPU with `trl-internal-testing/tiny-Qwen3ForCausalLM` (SFT → GRPO → evaluate → aggregate, test guard works); NOT yet run with the real Qwen3-1.7B (Mac has 8 GB; keep smoke runs at `--batch 1`). `TIMES` in main.py are estimates, update after Lars' first run. Original spec: Write train & eval code (Lars has the GPU compute; this Mac cannot train). Dev split: stratified ~90/10 train/silver-val from `data/train/train_final.jsonl`; NEVER touch test data until the final run. Components: SFT-LoRA Qwen3-1.7B (3 seeds) → GRPO from SFT (reward = −cost matrix from `src/build_workbooks.py` COSTS as a parameter + alarm bonus + valid-JSON reward; unit-test the reward) → eval harness (accuracy, linear weighted κ, macro-F1, mean cost, U1–U2 under-triage, alarm F1, JSON validity, bootstrap CI; blind-50 and AI-assisted-150 reported separately) → zero-shot baselines (Qwen3-1.7B, ≤8B 4-bit reference). Must run unchanged on Lars' GPU machine.
  2. ✅ DONE 2/12/2026 — git repo (branch `main`, first commit local; user creates the PRIVATE GitHub repo and pushes). `.gitignore` also excludes `data/split_manifest.json`, `data/persona_assignments.json`, `data/eval_personas.jsonl`, `data/generation/case_manifest_part.json` (test IDs/personas), future `data/reviewed/test_*`, `review_flags.json`, `agreement_blind50.json`, `results/test/`, `src/make_leakage_report.py` (hardcoded notes describe test cases), `runs/`, `logs/`. Before each commit: `git grep --cached -l "TEST-[0-9]"` should list only CLAUDE.md and review/README.md. Original spec: GitHub setup (local only, user pushes): `git init`, `.gitignore`, `requirements.txt` (exact versions), short top-level README, make paths in `data/train/validation_report.json` relative. PRIVATE repo. Exclude: `data/train_personas.jsonl` (1.9 GB), all test material (`data/test_metadata.json`, `review/triage_pediater_*.xlsx`, `review/ingevuld/`, `data/review_dispatch.json`, `data/leakage_candidates.json`, `data/leakage_report.json`, `data/leakage_train_check.json`, `data/generation/` raw test/dev batches + `case_plan.json`), `slides_nl.pdf`. INCLUDE the dev set (`data/dev_metadata.json`, `review/dev_pediater.xlsx`), code, `data/train/`, guidelines, CLAUDE.md. Test set goes to Lars only at the end, separately.
  3. NEXT (while waiting for pediatrician gold): verify the training set. Team (NOT clinicians) fills `review/train_handcontrole.xlsx` (rebuilt 3/12/2026, same 120 ids: tab `Instructie_team` + 4 non-clinical checks: bericht_bruikbaar, codes_oordeel (codes stated in text), motivering_klopt, urgentie_signaal (Consistent / Lijkt inconsistent / Kan ik niet beoordelen vs. the guide's written descriptions); non-consistent rows → `ids_voor_pediater`; judgements pre-filled with 'all fine', a row counts as checked only with initials in `beoordelaar`; Invulhulp on cells + hover notes on headers; report as data-quality check, labels stay silver) (120 = 24/level; filled copy → `review/ingevuld/train_handcontrole.xlsx`) → `python src/process_train_check.py` → `data/train/handcheck_results.json`. Decide from the results whether to drop flagged ids / a level before training (record the decision here).
  4. Then train on Lars' GPU: `python main.py` (silver_val only; never `--final` before the gold set is in). GRPO is skipped until the pediatrician-approved cost matrix exists (`python src/process_reviews.py --p1 review/ingevuld/triage_pediater_1.xlsx --costs-only` → `data/reviewed/cost_matrix.json`); `--proposal-costs` overrides (must be reported; rerun GRPO if the matrix changes). Zero-shot + SFT can run now. Smoke-test there first with `--seeds 1`, then update `TIMES` in main.py with real durations. Dev eval (`--dev`) once `data/reviewed/dev_reviewed.json` exists.
- Plan-conformity fixes (2/12/2026): `aggregate.py` now writes `comparisons.csv` with a paired case-level bootstrap (over all seeds) for mean cost, U1–U2 under-triage (+ relative change, plan: ≤ −1/3), over-triage, κw and accuracy; runs/metrics record `cost_source`.
- Decided 3/12/2026: no team inter-annotator agreement (hand check rows are split, no overlap) and no separate block-1 pilot with κ; the only κ is pediatrician vs pediatrician (blind-50). Do not re-propose; mention as limitation if block 1 is claimed.
- Decided: blind for the 50 shared items, AI-assisted verify/correct for the rest; project U1 = NTS U0+U1; xlsx review format.

## Conventions (keep consistent)
- Language: data, labels and guidelines in Dutch; code and comments in English.
- Location: project lives at `~/project_nlp/pediatrie` (moved out of the iCloud-synced ~/Documents on 2/12/2026).
- Python env: `~/.venvs/pediatrie` (outside the project folder).
- Layout:
  - `guidelines/` — guide v0.1 (never overwrite; new versions + `revisies.md`), `bronnen/` archived sources
  - `data/` — `test_metadata.json` (UNBLINDED, never share/train on), `dev_metadata.json`, `split_manifest.json`, `leakage_report.json`, `persona_assignments.json`, `eval_personas.jsonl`, `train_personas.jsonl` (299,680 personas, 1.9 GB), `generation/` (case plan, raw batches, provenance), `train/` (train plan, `raw/generations.jsonl` + `raw/runs.jsonl`, accepted `train_vignettes.jsonl`, `rejections.jsonl`, `validation_report.json`)
  - `review/` — workbooks sent to pediatricians; put returned files in `review/ingevuld/`
  - `src/` — `split_personas.py`, `make_case_plan.py`, `guide.py`, `assemble_cases.py`, `leakage_check.py` (also `--candidates` for future train data), `make_leakage_report.py`, `build_workbooks.py`, `verify_package.py`, `process_reviews.py`
- Case record: see `data/test_metadata.json` (`test_id`, `leeftijd_kind`, `beschrijving_ouder`, `intended_urgency` = generation target only, `ai_proposal{...}`, `is_blind_shared`, `persona_uuid`, `case_family_id`).
- Urgency outcomes: `U1`–`U5` or `Niet betrouwbaar te bepalen` (separate, not a 6th level). Symptom lists: A-codes; `Geen` = explicit empty.
- Model output JSON: `{"urgentie": "U1".."U5", "alarmsymptomen": [ids], "motivering": "..."}`.
- Test vignettes must never come from the training generator (different source/prompt, or written by hand) and must never be used in training.

## Working rules for agents
- Keep context short: give each subagent this file + one concrete task + exact input/output paths.
- Every number goes into a file (CSV/JSON); no numbers that exist only in chat.
- Update "Current phase" above when a phase finishes.
