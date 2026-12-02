"""Build the generation plan for the synthetic TRAINING vignettes.

One slot per vignette: target urgency (silver label), child age band, complaint family, caregiver persona
(from data/train_personas.jsonl only) and style attributes. Age band, complaint family and style are sampled
independently of the target urgency, so they cannot act as label shortcuts. Reserved eval personas are excluded
and the exclusion is re-checked here.
Output: data/train/train_plan.json
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_case_plan import AGE_BANDS, DIALECT, LENGTH, LITERACY, SPELLING, balanced, caregiver_relation, wchoice  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
LEVELS = ["U1", "U2", "U3", "U4", "U5"]
FAMILIES = [  # complaint families (same taxonomy as the eval plan, weights uniform-ish)
    ("koorts", 10), ("ademhaling", 10), ("maagdarm", 9), ("huid", 8), ("kno_oog", 8), ("trauma", 8),
    ("neuro", 7), ("buik_uro", 7), ("zuigeling_voeding", 6), ("ledematen", 6), ("intoxicatie", 5),
    ("allergie", 5), ("psychisch", 5), ("overig", 6),
]
PERSONA_KEYS = ["sex", "age", "education_level", "occupation", "municipality", "region", "household_type"]


def sample_personas(n, rng, exclude=frozenset()):
    """Reservoir-sample n eligible personas (age 18-75) from the 1.9 GB train export in one streaming pass."""
    res, seen = [], 0
    with open(ROOT / "data/train_personas.jsonl", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            if not 18 <= p["age"] <= 75 or p["uuid"] in exclude:
                continue
            seen += 1
            if len(res) < n:
                res.append(p)
            else:
                j = rng.randrange(seen)
                if j < n:
                    res[j] = p
    return res, seen


def make_slots(rng, sex_rng, personas, levels, start):
    """Slots for the given target levels. Age band, family, style and child sex are independent of the target."""
    n = len(levels)
    bands = balanced(rng, AGE_BANDS, n)
    fams = balanced(rng, FAMILIES, n)
    slots = []
    for i in range(n):
        p = personas[i]
        slots.append({
            "slot": f"train-{start + i:04d}", "target_urgency": levels[i], "age_band": bands[i],
            "complaint_family": fams[i], "persona_uuid": p["uuid"],
            "caregiver_relation": caregiver_relation(rng, p["age"]),
            "persona_summary": {k: p[k] for k in PERSONA_KEYS}, "persona_text": p["persona"],
            "style": {"length": wchoice(rng, LENGTH), "health_literacy": wchoice(rng, LITERACY),
                      "spelling_errors": wchoice(rng, SPELLING), "dialect": wchoice(rng, DIALECT),
                      "include_explicit_negation": rng.random() < 0.6},
        })
    # Child sex added after the pilots (19/20 pilot children were boys); separate RNG keeps all other fields unchanged.
    for slot, sex in zip(slots, balanced(sex_rng, [("jongen", 1), ("meisje", 1)], n)):
        slot["child_sex"] = sex
    return slots


def check_reserved(personas):
    reserved = set(sum(json.load(open(ROOT / "data/persona_assignments.json"))["groups"].values(), []))
    overlap = [p["uuid"] for p in personas if p["uuid"] in reserved]
    if overlap:
        sys.exit(f"reserved eval personas in train sample: {overlap[:5]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-level", type=int, default=300)
    ap.add_argument("--topup", help="append slots to the existing plan, e.g. U2=125,U5=50 (existing slots unchanged)")
    args = ap.parse_args()
    out = ROOT / "data/train"
    if args.topup:
        plan = json.load(open(out / "train_plan.json"))
        used = {s["persona_uuid"] for s in plan["slots"]}
        counts = {k: int(v) for k, v in (x.split("=") for x in args.topup.split(","))}
        seed = SEED + len(plan["slots"])  # deterministic given the plan history
        rng = random.Random(seed)
        levels = [lv for lv, c in counts.items() for _ in range(c)]
        personas, _ = sample_personas(len(levels), rng, exclude=used)
        check_reserved(personas)
        rng.shuffle(personas)
        rng.shuffle(levels)
        start = len(plan["slots"]) + 1
        new = make_slots(rng, random.Random(seed + 1), personas, levels, start)
        plan["slots"] += new
        plan.setdefault("topups", []).append({"seed": seed, "counts": counts, "first_slot": new[0]["slot"],
                                              "last_slot": new[-1]["slot"], "personas_excluded_already_used": len(used)})
        json.dump(plan, open(out / "train_plan.json", "w"), ensure_ascii=False, indent=1)
        print(f"appended {len(new)} slots {new[0]['slot']}..{new[-1]['slot']}; reserved overlap 0")
        return
    rng = random.Random(SEED)
    n = args.per_level * len(LEVELS)
    personas, n_eligible = sample_personas(n, rng)
    check_reserved(personas)
    rng.shuffle(personas)
    levels = [lv for lv in LEVELS for _ in range(args.per_level)]
    rng.shuffle(levels)
    slots = make_slots(rng, random.Random(SEED + 1), personas, levels, 1)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"seed": SEED, "per_level": args.per_level, "n_eligible_train_personas": n_eligible,
               "reserved_overlap": 0, "slots": slots}, open(out / "train_plan.json", "w"), ensure_ascii=False, indent=1)
    print(n, "slots from", n_eligible, "eligible train personas; reserved overlap 0")


if __name__ == "__main__":
    main()
