"""Stratified ~90/10 split of the accepted training vignettes into SFT/GRPO train and a silver validation set.

Usage: python src/make_dev_split.py  -> data/train/sft_split.json
Stratified by urgency, seed 42. The silver-val set is for model selection only; test data is never touched.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "data/train/train_final.jsonl"
SEED, VAL_FRAC = 42, 0.10


def main():
    by_level = defaultdict(list)
    for line in open(ROOT / SOURCE):
        r = json.loads(line)
        by_level[r["urgentie"]].append(r["train_id"])
    rng = random.Random(SEED)
    train, val = [], []
    for level in sorted(by_level):
        ids = sorted(by_level[level])
        rng.shuffle(ids)
        k = round(len(ids) * VAL_FRAC)
        val += ids[:k]
        train += ids[k:]
    out = {"source": SOURCE, "seed": SEED, "val_frac": VAL_FRAC, "stratified_by": "urgentie",
           "n_train": len(train), "n_val": len(val),
           "val_per_level": {lv: sum(i in set(val) for i in ids) for lv, ids in sorted(by_level.items())},
           "train_ids": sorted(train), "val_ids": sorted(val)}
    json.dump(out, open(ROOT / "data/train/sft_split.json", "w"), indent=1)
    print(f"train {len(train)}, silver_val {len(val)}: {out['val_per_level']}")


if __name__ == "__main__":
    main()
