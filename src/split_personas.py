"""Reserve evaluation personas from Nemotron-Personas-Belgium (nl_BE) and export the rest for training.

Groups (mutually exclusive, seed=42): test_active 200, test_reserve 50, dev_active 50, dev_reserve 20.
Everything else -> data/train_personas.jsonl. Writes data/persona_assignments.json and the
persona part of data/split_manifest.json, then re-reads the training export to verify separation.
"""
import json
import platform
import random
from datetime import datetime, timezone
from pathlib import Path

import datasets
import huggingface_hub
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPO = "nvidia/Nemotron-Personas-Belgium"
SPLIT = "nl_BE"
SEED = 42
GROUPS = [("test_active", 200), ("test_reserve", 50), ("dev_active", 50), ("dev_reserve", 20)]
# Caregiver eligibility for evaluation personas only (parents and grandparents of a 0-16 y child).
MIN_AGE, MAX_AGE = 18, 75


def main():
    info = HfApi().dataset_info(REPO)
    revision = info.sha
    # Only the nl_BE parquet is fetched (the other language splits are not needed).
    ds = datasets.load_dataset(REPO, split=SPLIT, revision=revision,
                               data_files={SPLIT: f"data/{SPLIT}.parquet"})
    uuids = ds["uuid"]
    ages = ds["age"]
    assert len(set(uuids)) == len(uuids), "duplicate uuids in source split"

    eligible = sorted(u for u, a in zip(uuids, ages) if MIN_AGE <= a <= MAX_AGE)
    rng = random.Random(SEED)
    picked = rng.sample(eligible, sum(n for _, n in GROUPS))
    assignments, i = {}, 0
    for name, n in GROUPS:
        assignments[name] = picked[i:i + n]
        i += n
    reserved = set(picked)
    assert len(reserved) == 320

    # Keep only the fields needed to write the caregiver voice for evaluation personas.
    keep = ["uuid", "persona", "professional_persona", "cultural_background", "sex", "age",
            "marital_status", "household_type", "education_level", "occupation", "municipality", "region"]
    eval_rows = {}
    n_train = 0
    with open(DATA / "train_personas.jsonl", "w", encoding="utf-8") as f:
        for row in ds:
            if row["uuid"] in reserved:
                eval_rows[row["uuid"]] = {k: row[k] for k in keep}
            else:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_train += 1

    with open(DATA / "eval_personas.jsonl", "w", encoding="utf-8") as f:
        for name, _ in GROUPS:
            for u in assignments[name]:
                f.write(json.dumps({"group": name, **eval_rows[u]}, ensure_ascii=False) + "\n")

    # Verification: re-read the training export from disk.
    train_uuids = set()
    with open(DATA / "train_personas.jsonl", encoding="utf-8") as f:
        for line in f:
            train_uuids.add(json.loads(line)["uuid"])
    overlap = sorted(reserved & train_uuids)
    pairwise = {f"{a}&{b}": len(set(assignments[a]) & set(assignments[b]))
                for k, (a, _) in enumerate(GROUPS) for b, _ in GROUPS[k + 1:]}
    check = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "source_rows": len(uuids),
        "train_rows_written": n_train,
        "train_unique_uuids_reread": len(train_uuids),
        "reserved_total": len(reserved),
        "reserved_in_train_export": len(overlap),
        "pairwise_group_overlap": pairwise,
        "rows_accounted_for": n_train + len(reserved) == len(uuids),
        "passed": not overlap and all(v == 0 for v in pairwise.values()) and n_train + len(reserved) == len(uuids),
    }
    json.dump({"seed": SEED, "groups": assignments, "uuid_separation_check": check},
              open(DATA / "persona_assignments.json", "w"), indent=1)
    persona_manifest = {
        "dataset": REPO, "split": SPLIT, "revision": revision,
        "dataset_last_modified": info.last_modified.isoformat() if info.last_modified else None,
        "seed": SEED,
        "eligibility_for_eval_personas": f"persona age {MIN_AGE}-{MAX_AGE} (caregiver plausibility); training export is unfiltered",
        "eligible_pool_size": len(eligible),
        "group_sizes": {n: len(assignments[n]) for n, _ in GROUPS},
        "train_export": "data/train_personas.jsonl",
        "uuid_separation_check": check,
        "software": {"python": platform.python_version(), "datasets": datasets.__version__,
                     "huggingface_hub": huggingface_hub.__version__},
    }
    json.dump(persona_manifest, open(DATA / "persona_manifest_part.json", "w"), indent=1)
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
