"""Build the generation plan: one slot per vignette with intended urgency, child age band,
caregiver persona and style attributes.

Style attributes (length, health literacy, spelling errors, dialect strength) and age band are
sampled independently of the intended urgency, so they cannot act as shortcuts for the label.
Output: data/generation/case_plan.json
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
PER_LEVEL = {"test": 40, "dev": 10}
LEVELS = ["U1", "U2", "U3", "U4", "U5"]
AGE_BANDS = [  # (band, weight, display hint)
    ("neonaat_0-28d", 7, "dagen"), ("zuigeling_1-3m", 9, "weken/maanden"),
    ("zuigeling_3-12m", 14, "maanden"), ("peuter_1-3j", 20, "maanden/jaar"),
    ("kleuter_3-6j", 16, "jaar"), ("schoolkind_6-12j", 18, "jaar"), ("adolescent_12-16j", 16, "jaar"),
]
LENGTH = [("kort (1-2 zinnen)", 30), ("middel (3-5 zinnen)", 45), ("lang (6+ zinnen)", 25)]
LITERACY = [("laag", 30), ("gemiddeld", 45), ("hoog", 25)]
SPELLING = [("geen", 55), ("enkele", 35), ("veel", 10)]
DIALECT = [("standaardtaal", 30), ("licht Vlaams", 45), ("sterk Vlaams/tussentaal", 25)]


def wchoice(rng, items):
    return rng.choices([i[0] for i in items], weights=[i[1] for i in items])[0]


def balanced(rng, items, n):
    """Draw n values whose counts follow the weights as closely as possible, then shuffle."""
    total = sum(w for _, w, *_ in items)
    out = []
    for name, w, *_ in items:
        out += [name] * round(n * w / total)
    while len(out) < n:
        out.append(wchoice(rng, [(i[0], i[1]) for i in items]))
    out = out[:n]
    rng.shuffle(out)
    return out


def caregiver_relation(rng, persona_age):
    if persona_age >= 58:
        return rng.choice(["grootmoeder/grootvader", "grootmoeder/grootvader", "ouder (laat ouderschap)"])
    if persona_age >= 50:
        return rng.choice(["ouder", "ouder", "grootouder"])
    return rng.choice(["ouder", "ouder", "ouder", "plusouder", "pleegouder"])


def main():
    rng = random.Random(SEED)
    personas = [json.loads(l) for l in open(ROOT / "data/eval_personas.jsonl", encoding="utf-8")]
    by_group = {}
    for p in personas:
        by_group.setdefault(p["group"], []).append(p)
    slots = []
    for split, per in PER_LEVEL.items():
        n = per * len(LEVELS)
        levels = [lv for lv in LEVELS for _ in range(per)]
        rng.shuffle(levels)
        bands = balanced(rng, AGE_BANDS, n)
        active = by_group[f"{split}_active"][:]
        rng.shuffle(active)
        for i in range(n):
            p = active[i]
            slots.append({
                "slot": f"{split}-{i + 1:03d}", "split": split, "intended_urgency": levels[i],
                "age_band": bands[i], "persona_uuid": p["uuid"],
                "caregiver_relation": caregiver_relation(rng, p["age"]),
                "persona_summary": {k: p[k] for k in ["sex", "age", "education_level", "occupation",
                                                      "municipality", "region", "household_type"]},
                "persona_text": p["persona"],
                "style": {"length": wchoice(rng, LENGTH), "health_literacy": wchoice(rng, LITERACY),
                          "spelling_errors": wchoice(rng, SPELLING), "dialect": wchoice(rng, DIALECT),
                          "include_explicit_negation": rng.random() < 0.6},
            })
    out = ROOT / "data/generation"
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"seed": SEED, "slots": slots}, open(out / "case_plan.json", "w"), ensure_ascii=False, indent=1)
    print(len(slots), "slots")


if __name__ == "__main__":
    main()
