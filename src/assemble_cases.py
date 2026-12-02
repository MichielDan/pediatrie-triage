"""Validate generated vignettes, shuffle per split, assign neutral IDs, select the blind shared subset
and write data/test_metadata.json, data/dev_metadata.json and the case part of the split manifest.

Inputs: data/generation/case_plan.json, data/generation/raw/batch_*.jsonl, data/generation/provenance.json
"""
import glob
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guide  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
LEVELS = ["U1", "U2", "U3", "U4", "U5"]
NBB = "Niet betrouwbaar te bepalen"
CODES = {a[0]: a[1] for a in guide.ALARM}
BLIND_PER_LEVEL = 10
BAND_RANGES = {  # months, inclusive lower / exclusive upper
    "neonaat_0-28d": (0, 28 / 30.4375 + 1e-9), "zuigeling_1-3m": (28 / 30.4375, 3), "zuigeling_3-12m": (3, 12),
    "peuter_1-3j": (12, 37), "kleuter_3-6j": (36, 72), "schoolkind_6-12j": (72, 144), "adolescent_12-16j": (144, 204),
}
UNIT_MONTHS = {"dag": 1 / 30.4375, "dagen": 1 / 30.4375, "week": 7 / 30.4375, "weken": 7 / 30.4375,
               "maand": 1, "maanden": 1, "jaar": 12}


def age_months(display):
    m = re.fullmatch(r"(\d+(?:,\d+)?) (dag|dagen|week|weken|maand|maanden|jaar)", display)
    if not m:
        raise ValueError(f"unparseable age: {display}")
    return float(m.group(1).replace(",", ".")) * UNIT_MONTHS[m.group(2)]


def text_age_conflicts(text, display):
    """Ages written in the message that differ from the displayed age (number + unit mentions)."""
    found = re.findall(r"(\d+(?:,\d+)?)\s?(?:j\b|jaar|maand(?:en)?|weken|week|dagen)", text)
    shown = display.split()[0]
    return [f for f in found if f != shown]


def code_list(codes):
    return [{"code": c, "label": CODES[c]} for c in codes]


def main():
    plan = {s["slot"]: s for s in json.load(open(ROOT / "data/generation/case_plan.json"))["slots"]}
    prov = json.load(open(ROOT / "data/generation/provenance.json"))
    rows = [json.loads(l) for f in sorted(glob.glob(str(ROOT / "data/generation/raw/batch_*.jsonl")))
            for l in open(f, encoding="utf-8") if l.strip()]
    errors, warnings = [], []
    seen = Counter(r["slot"] for r in rows)
    errors += [f"duplicate slot {s}" for s, n in seen.items() if n > 1]
    errors += [f"missing slot {s}" for s in plan if s not in seen]
    for r in rows:
        p = plan[r["slot"]]
        if r["u"] not in LEVELS + [NBB]:
            errors.append(f"{r['slot']}: bad urgency {r['u']}")
        for c in r["pres"] + r["abs"]:
            if c not in CODES:
                errors.append(f"{r['slot']}: unknown code {c}")
        if set(r["pres"]) & set(r["abs"]):
            errors.append(f"{r['slot']}: code both present and absent")
        if r["info"] not in ("Ja", "Nee"):
            errors.append(f"{r['slot']}: bad info {r['info']}")
        lo, hi = BAND_RANGES[p["age_band"]]
        am = age_months(r["age"])
        if not lo <= am < hi:
            errors.append(f"{r['slot']}: age {r['age']} outside band {p['age_band']}")
        for c in text_age_conflicts(r["text"], r["age"]):
            warnings.append(f"{r['slot']}: number '{c}' with age unit in text differs from displayed age {r['age']}")
    if errors:
        print("\n".join(errors))
        sys.exit(1)

    rng = random.Random(SEED)
    out = {}
    for split, prefix in (("test", "TEST"), ("dev", "DEV")):
        srows = sorted([r for r in rows if plan[r["slot"]]["split"] == split], key=lambda r: r["slot"])
        rng.shuffle(srows)
        cases = []
        for i, r in enumerate(srows, 1):
            p = plan[r["slot"]]
            cid = f"{prefix}-{i:03d}"
            cases.append({
                f"{split}_id": cid, "split": split, "generation_slot": r["slot"],
                "persona_uuid": p["persona_uuid"], "caregiver_relation": r["rel"],
                "leeftijd_kind": r["age"], "leeftijd_maanden": round(age_months(r["age"]), 2), "age_band": p["age_band"],
                "beschrijving_ouder": r["text"], "intended_urgency": p["intended_urgency"],
                "complaint_family": r["fam"], "case_family_id": f"FAM-{cid}", "style_targets": p["style"],
                "ai_proposal": {
                    "voorstel_urgentie": r["u"],
                    "voorstel_alarmsymptomen_aanwezig": code_list(r["pres"]),
                    "voorstel_alarmsymptomen_afwezig": code_list(r["abs"]),
                    "voorstel_voldoende_informatie": r["info"],
                    "voorstel_vervolgvraag": r["q"], "redenering": r["why"]},
                "generation_provenance_ref": "data/generation/provenance.json",
                "is_blind_shared": False,
            })
        out[split] = cases

    # Blind shared subset: 10 test cases per intended urgency, seed 42.
    brng = random.Random(SEED)
    blind_ids = []
    for lv in LEVELS:
        pool = sorted(c["test_id"] for c in out["test"] if c["intended_urgency"] == lv)
        blind_ids += brng.sample(pool, BLIND_PER_LEVEL)
    for c in out["test"]:
        c["is_blind_shared"] = c["test_id"] in blind_ids

    header = {"status": "KANDIDAAT-onderzoeksmateriaal; AI-voorstellen zijn niet klinisch gevalideerd",
              "annotation_guide_version": guide.VERSION, "seed": SEED, "generation_provenance": prov}
    json.dump({**header, "warning": "ONGEBLINDE TESTMETADATA — niet delen met reviewers, niet gebruiken voor training, prompt-tuning of retrieval",
               "cases": out["test"]}, open(ROOT / "data/test_metadata.json", "w"), ensure_ascii=False, indent=1)
    json.dump({**header, "cases": out["dev"]}, open(ROOT / "data/dev_metadata.json", "w"), ensure_ascii=False, indent=1)
    part = {
        "n_test": len(out["test"]), "n_dev": len(out["dev"]),
        "intended_urgency_counts": {s: dict(sorted(Counter(c["intended_urgency"] for c in out[s]).items())) for s in out},
        "proposal_urgency_counts": {s: dict(sorted(Counter(c["ai_proposal"]["voorstel_urgentie"] for c in out[s]).items())) for s in out},
        "blind_shared_ids": sorted(blind_ids),
        "blind_intended_counts": dict(sorted(Counter(c["intended_urgency"] for c in out["test"] if c["is_blind_shared"]).items())),
        "age_band_counts": {s: dict(sorted(Counter(c["age_band"] for c in out[s]).items())) for s in out},
        "complaint_family_counts": {s: dict(sorted(Counter(c["complaint_family"] for c in out[s]).items())) for s in out},
        "text_age_warnings": warnings,
    }
    json.dump(part, open(ROOT / "data/generation/case_manifest_part.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in part.items() if k != "blind_shared_ids"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
