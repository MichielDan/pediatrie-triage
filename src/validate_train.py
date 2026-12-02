"""Validate training data: generated message + blind label -> accepted set + rejections + report.

Inputs: data/train/train_plan.json, data/train/raw/generations.jsonl, data/train/raw/labels.jsonl
        (last successful record per slot in each).
Outputs: data/train/train_vignettes.jsonl, data/train/rejections.jsonl, data/train/validation_report.json

A vignette is accepted only if the message passes the format rules AND the blind label (different model, target not
shown) equals the target urgency. The label stays a silver label (LLM, not clinician-reviewed). Alarm codes outside
the age context stated in guide v0.1 are removed deterministically and logged. Leakage against test/dev is separate:
  python src/leakage_check.py --candidates data/train/train_vignettes.jsonl --text-field bericht
"""
import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guide  # noqa: E402
from assemble_cases import BAND_RANGES, age_months, text_age_conflicts  # noqa: E402
from leakage_check import normalize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CODES = {a[0] for a in guide.ALARM}
URGENCIES = {"U1", "U2", "U3", "U4", "U5", "Niet betrouwbaar te bepalen"}
SHORTCUT = re.compile(r"\bU[1-5]\b|urgent|triage|\bcode\s?A?\d", re.I)
ENGLISH = re.compile(r"\b(the|and|my|is not|with|he has|she has)\b", re.I)
AGE_LIMIT = {"A09": 6, "A11": 12}  # months; guide v0.1: A09 NICE <6 months, A11 'zuigelingen' (<12 months)


def rel(path):
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def parse(text):
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    m = re.search(r"\{.*\}", t, re.S)
    return json.loads(m.group(0) if m else t)


def check_message(slot, d):
    """Rejection reasons for a generated message (empty = ok)."""
    if not isinstance(d, dict) or not {"leeftijd_kind", "bericht"} <= d.keys():
        return ["missing_keys"]
    txt = d["bericht"]
    if not isinstance(txt, str) or len(txt.strip()) < 30:
        return ["message_too_short"]
    reasons = []
    try:
        lo, hi = BAND_RANGES[slot["age_band"]]
        if not lo <= age_months(d["leeftijd_kind"]) < hi:
            reasons.append("age_outside_band")
    except (ValueError, TypeError):
        reasons.append("age_unparseable")
    if SHORTCUT.search(txt):
        reasons.append("label_shortcut_in_message")
    if len(ENGLISH.findall(txt)) >= 2:
        reasons.append("not_dutch")
    return reasons


def clean_label(lab, months):
    """Validate a blind label; drop codes outside their age context. Returns (label, reasons, removed_codes)."""
    if not isinstance(lab, dict) or lab.get("urgentie") not in URGENCIES:
        return None, ["label_invalid_urgency"], []
    pres, abs_ = lab.get("alarmsymptomen_aanwezig"), lab.get("alarmsymptomen_afwezig")
    if not (isinstance(pres, list) and isinstance(abs_, list)) or not set(pres + abs_) <= CODES:
        return None, ["label_invalid_alarm_codes"], []
    if lab.get("voldoende_informatie") not in ("Ja", "Nee"):
        return None, ["label_invalid_voldoende_informatie"], []
    if not isinstance(lab.get("motivering"), str) or len(lab["motivering"]) < 15:
        return None, ["label_missing_motivering"], []
    removed = [(c, k) for k, lst in (("aanwezig", pres), ("afwezig", abs_)) for c in lst
               if c in AGE_LIMIT and months >= AGE_LIMIT[c]]
    removed += [(c, "afwezig_ook_aanwezig") for c in abs_ if c in pres]
    drop = {(c, k) for c, k in removed}
    out = dict(lab)
    out["alarmsymptomen_aanwezig"] = sorted({c for c in pres if (c, "aanwezig") not in drop})
    out["alarmsymptomen_afwezig"] = sorted({c for c in abs_ if (c, "afwezig") not in drop and c not in pres})
    return out, [], removed


def shortcut_stats(accepted):
    """Surface features per accepted urgency: a strong trend means a possible label shortcut for the trained model."""
    out = {}
    for lv in ["U1", "U2", "U3", "U4", "U5"]:
        t = [a["bericht"].lower() for a in accepted if a["urgentie"] == lv]
        if t:
            words = sorted(len(x.split()) for x in t)
            out[lv] = {"n": len(t), "median_words": words[len(words) // 2],
                       "share_geen_koorts": round(sum("geen koorts" in x for x in t) / len(t), 3),
                       "share_any_geen": round(sum(re.search(r"\bgeen\b", x) is not None for x in t) / len(t), 3),
                       "share_question_mark": round(sum("?" in x for x in t) / len(t), 3)}
    return out


def last_ok(path):
    recs = {}
    if Path(path).exists():
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if "error" not in r:
                recs[r["slot"]] = r
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", default=str(ROOT / "data/train/raw/generations.jsonl"))
    ap.add_argument("--labels", default=str(ROOT / "data/train/raw/labels.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "data/train"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    plan = {s["slot"]: s for s in json.load(open(ROOT / "data/train/train_plan.json"))["slots"]}
    gens, labels = last_ok(args.generations), last_ok(args.labels)
    accepted, rejected, warnings, code_removals, seen = [], [], [], [], {}
    confusion = Counter()
    for sid in sorted(gens):
        g, slot = gens[sid], plan[sid]
        rej = {"slot": sid, "target_urgency": slot["target_urgency"], "response_text": g["response_text"]}
        try:
            d = parse(g["response_text"])
            reasons = check_message(slot, d)
        except (json.JSONDecodeError, AttributeError, TypeError):
            d, reasons = None, ["invalid_json"]
        if g.get("finish_reason") == "length":
            reasons.append("truncated")
        if not reasons:
            key = normalize(d["bericht"])
            if key in seen:
                reasons.append(f"exact_duplicate_of:{seen[key]}")
            seen.setdefault(key, sid)
        if reasons:
            rejected.append({**rej, "stage": "message", "reasons": reasons})
            continue
        if sid not in labels:
            rejected.append({**rej, "stage": "label", "reasons": ["label_missing"], "message": d})
            continue
        try:
            raw_lab = parse(labels[sid]["response_text"])
        except (json.JSONDecodeError, AttributeError, TypeError):
            raw_lab = None
        lab, reasons, removed = clean_label(raw_lab, age_months(d["leeftijd_kind"]))
        if reasons:
            rejected.append({**rej, "stage": "label", "reasons": reasons, "message": d, "label_raw": raw_lab})
            continue
        confusion[(slot["target_urgency"], lab["urgentie"])] += 1
        if lab["urgentie"] != slot["target_urgency"]:
            rejected.append({**rej, "stage": "agreement", "reasons": ["blind_label_differs_from_target"],
                             "message": d, "label": lab})
            continue
        if removed:
            code_removals.append({"slot": sid, "removed": removed})
        conflicts = text_age_conflicts(d["bericht"], d["leeftijd_kind"])
        if conflicts:
            warnings.append({"slot": sid, "type": "number_with_age_unit_differs_from_displayed_age", "found": conflicts})
        accepted.append({
            "train_id": sid, "leeftijd_kind": d["leeftijd_kind"], "bericht": d["bericht"],
            "urgentie": lab["urgentie"], "alarmsymptomen_aanwezig": lab["alarmsymptomen_aanwezig"],
            "alarmsymptomen_afwezig": lab["alarmsymptomen_afwezig"], "voldoende_informatie": lab["voldoende_informatie"],
            "motivering": lab["motivering"],
            "label_type": "silver: generation target confirmed by a blind LLM label; not clinician-reviewed",
            "age_band": slot["age_band"], "child_sex": slot["child_sex"], "complaint_family": slot["complaint_family"],
            "persona_uuid": slot["persona_uuid"], "style_targets": slot["style"],
            "generator": {k: g[k] for k in ("model", "provider", "prompt_version", "sampling")},
            "labeller": {k: labels[sid][k] for k in ("model", "provider", "prompt_version", "sampling")},
        })
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "train_vignettes.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(a, ensure_ascii=False) + "\n" for a in accepted)
    with open(out_dir / "rejections.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(a, ensure_ascii=False) + "\n" for a in rejected)
    n = len(gens)
    levels = ["U1", "U2", "U3", "U4", "U5", "Niet betrouwbaar te bepalen"]
    report = {
        "validated_at": datetime.now(timezone.utc).isoformat(), "inputs": [rel(args.generations), rel(args.labels)],
        "n_plan_slots": len(plan), "n_generated": n, "n_labelled": len(labels),
        "n_accepted": len(accepted), "n_rejected": len(rejected),
        "rejection_rate": round(len(rejected) / n, 4) if n else None,
        "rejections_by_stage": dict(Counter(r["stage"] for r in rejected)),
        "rejection_reasons": dict(Counter(x.split(":")[0] for r in rejected for x in r["reasons"])),
        "accepted_per_urgency": dict(sorted(Counter(a["urgentie"] for a in accepted).items())),
        "target_vs_blind_label": {t: {l: confusion[(t, l)] for l in levels if confusion[(t, l)]} for t in levels[:5]},
        "shortcut_check_per_urgency": shortcut_stats(accepted),
        "n_code_removals": len(code_removals), "code_removals": code_removals,
        "n_age_warnings": len(warnings), "age_warnings": warnings,
        "note": "Rule-based + blind-label agreement filter. Leakage vs test/dev and the >=100 manual check are separate steps.",
    }
    json.dump(report, open(out_dir / "validation_report.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("age_warnings", "code_removals")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
