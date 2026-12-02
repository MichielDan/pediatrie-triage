"""Summarise the team's manual check of the training vignettes (review/train_handcontrole.xlsx, filled in).

A blank judgement is never counted as approval: a row counts as checked only when all three judgements are filled.
Writes data/train/handcheck_results.json with usable / urgency / code agreement rates (overall, per silver urgency,
per reviewer) and the ids the team judged unusable or mislabelled. Nothing is removed from the training set here.

  python src/process_train_check.py [--file review/ingevuld/train_handcontrole.xlsx]
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
JUDGED = ["bericht_bruikbaar", "urgentie_oordeel", "codes_oordeel"]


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
    return {"bericht_bruikbaar": rate(rows, "bericht_bruikbaar", "Ja"),
            "urgentie_akkoord": rate(rows, "urgentie_oordeel", "Akkoord"),
            "codes_akkoord": rate(rows, "codes_oordeel", "Akkoord"),
            "urgentie_oordelen": dict(Counter(r["urgentie_oordeel"] for r in rows)),
            "bericht_oordelen": dict(Counter(r["bericht_bruikbaar"] for r in rows)),
            "codes_oordelen": dict(Counter(r["codes_oordeel"] for r in rows))}


def main():
    ap = argparse.ArgumentParser()
    default = ROOT / "review/ingevuld/train_handcontrole.xlsx"
    ap.add_argument("--file", default=str(default if default.exists() else ROOT / "review/train_handcontrole.xlsx"))
    ap.add_argument("--out", default=str(ROOT / "data/train/handcheck_results.json"))
    args = ap.parse_args()
    ws = openpyxl.load_workbook(args.file, data_only=True).worksheets[0]
    all_rows = list(ws.iter_rows(values_only=True))
    hr = next(i for i, r in enumerate(all_rows) if r and r[0] == "train_id")
    hdr = list(all_rows[hr])
    rows = [dict(zip(hdr, r)) for r in all_rows[hr + 1:] if r and r[0]]
    for r in rows:
        for k in JUDGED + ["opmerking", "beoordelaar"]:
            r[k] = r[k].strip() if isinstance(r[k], str) and r[k].strip() else None
    sample_ids = json.load(open(ROOT / "data/train/handcheck_sample.json"))["ids"]
    checked = [r for r in rows if all(r[k] for k in JUDGED)]
    partial = [r["train_id"] for r in rows if any(r[k] for k in JUDGED) and r not in checked]
    by_level, by_reviewer = defaultdict(list), defaultdict(list)
    for r in checked:
        by_level[r["urgentie (zilver)"]].append(r)
        by_reviewer[r["beoordelaar"] or "onbekend"].append(r)
    out = {
        "processed_at": datetime.now(timezone.utc).isoformat(), "file": str(args.file),
        "review_type": "project team check of synthetic training data (not a clinical review)",
        "n_rows": len(rows), "rows_match_sample": sorted(r["train_id"] for r in rows) == sorted(sample_ids),
        "n_checked": len(checked), "n_not_checked": len(rows) - len(checked) - len(partial),
        "partially_filled_ids": partial,
        "overall": summary(checked) if checked else None,
        "per_silver_urgency": {lv: summary(v) for lv, v in sorted(by_level.items())},
        "per_reviewer": {k: summary(v) for k, v in sorted(by_reviewer.items())},
        "ids_bericht_onbruikbaar": [r["train_id"] for r in checked if r["bericht_bruikbaar"] != "Ja"],
        "ids_urgentie_te_hoog": [r["train_id"] for r in checked if r["urgentie_oordeel"] == "Te hoog"],
        "ids_urgentie_te_laag": [r["train_id"] for r in checked if r["urgentie_oordeel"] == "Te laag"],
        "comments": {r["train_id"]: r["opmerking"] for r in checked if r["opmerking"]},
        "note": "Rates with 95% Wilson intervals. Unchecked rows are excluded, never counted as approval. "
                "Nothing is removed from data/train/train_final.jsonl by this script.",
    }
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)
    print(f"checked {len(checked)}/{len(rows)}, partial {len(partial)}")
    if checked:
        o = out["overall"]
        print({k: (o[k]["rate"], o[k]["ci95"]) for k in ("bericht_bruikbaar", "urgentie_akkoord", "codes_akkoord")})


if __name__ == "__main__":
    main()
