"""Summarise the team's manual check of the training vignettes (review/train_handcontrole.xlsx, filled in).

The team are not clinicians: the check covers data quality and label-text consistency, not clinical correctness.
The four judgements are pre-filled with 'all fine', so a pre-filled value is never counted as approval on its own:
a row counts as checked only when the reviewer's initials are in `beoordelaar` and all four judgements are filled.
Rows with changed judgements but no initials (forgotten sign-off) are reported as partial.
Writes data/train/handcheck_results.json with rates (overall, per silver urgency, per reviewer) for usable message,
codes supported by the text, rationale faithful to the message and urgency consistent with the guide's written
descriptions, plus `ids_voor_pediater` (urgency 'Lijkt inconsistent' or 'Kan ik niet beoordelen').
Nothing is removed from the training set here.

  python src/process_train_check.py [--file review/ingevuld/train_handcontrole.xlsx]
"""
import argparse
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
JUDGED = ["bericht_bruikbaar", "codes_oordeel", "motivering_klopt", "urgentie_signaal"]
RATES = {"bericht_bruikbaar": "Ja", "codes_oordeel": "Akkoord", "motivering_klopt": "Ja", "urgentie_signaal": "Consistent"}
DEFAULTS = RATES  # the pre-filled values in the workbook (build_train_check.DEFAULTS)


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion (small n)."""
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def rate(rows, key, ok):
    k = sum(r[key] == ok for r in rows)
    return {"n": len(rows), "k": k, "rate": round(k / len(rows), 3) if rows else None, "ci95": wilson(k, len(rows))}


def summary(rows):
    out = {f"{k}_ok": rate(rows, k, ok) for k, ok in RATES.items()}
    out["all_ok"] = rate([{"x": all(r[k] == ok for k, ok in RATES.items())} for r in rows], "x", True)
    out.update({f"{k}_oordelen": dict(Counter(r[k] for r in rows)) for k in JUDGED})
    return out


def main():
    ap = argparse.ArgumentParser()
    default = ROOT / "review/ingevuld/train_handcontrole.xlsx"
    ap.add_argument("--file", default=str(default if default.exists() else ROOT / "review/train_handcontrole.xlsx"))
    ap.add_argument("--out", default=str(ROOT / "data/train/handcheck_results.json"))
    args = ap.parse_args()
    wb = openpyxl.load_workbook(args.file, data_only=True)
    ws = next(w for w in wb.worksheets if w.title.startswith("Handcontrole_"))
    all_rows = list(ws.iter_rows(values_only=True))
    hr = next(i for i, r in enumerate(all_rows) if r and r[0] == "train_id")
    hdr = list(all_rows[hr])
    rows = [dict(zip(hdr, r)) for r in all_rows[hr + 1:] if r and r[0]]
    for r in rows:
        for k in JUDGED + ["opmerking", "beoordelaar"]:
            r[k] = r[k].strip() if isinstance(r[k], str) and r[k].strip() else None
    sample_ids = json.load(open(ROOT / "data/train/handcheck_sample.json"))["ids"]
    checked = [r for r in rows if r["beoordelaar"] and all(r[k] for k in JUDGED)]
    partial = [r["train_id"] for r in rows if r not in checked
               and (r["beoordelaar"] or any(r[k] != DEFAULTS[k] for k in JUDGED))]
    by_level, by_reviewer = defaultdict(list), defaultdict(list)
    for r in checked:
        by_level[r["urgentie (zilver)"]].append(r)
        by_reviewer[r["beoordelaar"] or "onbekend"].append(r)
    out = {
        "processed_at": datetime.now(timezone.utc).isoformat(), "file": os.path.relpath(args.file, ROOT),
        "review_type": "project team check (non-clinicians) of data quality and label-text consistency; "
                       "labels remain silver (LLM), not clinician-reviewed",
        "n_rows": len(rows), "rows_match_sample": sorted(r["train_id"] for r in rows) == sorted(sample_ids),
        "n_checked": len(checked), "n_not_checked": len(rows) - len(checked) - len(partial),
        "partially_filled_ids": partial,
        "overall": summary(checked) if checked else None,
        "per_silver_urgency": {lv: summary(v) for lv, v in sorted(by_level.items())},
        "per_reviewer": {k: summary(v) for k, v in sorted(by_reviewer.items())},
        "ids_bericht_onbruikbaar": [r["train_id"] for r in checked if r["bericht_bruikbaar"] != "Ja"],
        "ids_codes_niet_akkoord": [r["train_id"] for r in checked if r["codes_oordeel"] != "Akkoord"],
        "ids_motivering_niet_ok": [r["train_id"] for r in checked if r["motivering_klopt"] != "Ja"],
        "ids_voor_pediater": [r["train_id"] for r in checked if r["urgentie_signaal"] != "Consistent"],
        "comments": {r["train_id"]: r["opmerking"] for r in checked if r["opmerking"]},
        "note": "Rates with 95% Wilson intervals. Judgements were pre-filled with 'all fine'; a row counts as checked "
                "only with the reviewer's initials. Unchecked rows are excluded, never counted as approval. "
                "Nothing is removed from data/train/train_final.jsonl by this script.",
    }
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)
    print(f"checked {len(checked)}/{len(rows)}, partial {len(partial)}")
    if checked:
        o = out["overall"]
        print({k: (o[k]["rate"], o[k]["ci95"]) for k in [f"{j}_ok" for j in RATES] + ["all_ok"]})
        print(f"for the pediatrician: {len(out['ids_voor_pediater'])} rows")


if __name__ == "__main__":
    main()
