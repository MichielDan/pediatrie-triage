"""Aggregate evaluation results over seeds and compare systems with a paired bootstrap.

Usage: python src/aggregate.py --split test [--compare grpo:sft sft:zeroshot grpo:zeroshot]
System = metrics-file name without its `_s<seed>` suffix (sft_s1, sft_s2, sft_s3 -> sft).
Outputs results/<split>/summary.json and summary.csv (mean, sd over seeds per subset).
Paired comparison per subset: per-case cost and U1-U2 under-triage, each first averaged over the seeds of a system.
"""
import argparse
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import LEVELS, SCALARS, paired_bootstrap_diff  # noqa: E402
from reward import load_costs  # noqa: E402
from triage_task import ROOT  # noqa: E402


def system_of(name):
    return re.sub(r"_s\d+$", "", name)


def per_case(pred_files, costs, subset):
    """case id -> (mean cost, mean under-triage of a gold U1/U2 case or None) over the seeds of one system."""
    acc = defaultdict(list)
    for f in pred_files:
        for r in map(json.loads, open(f)):
            if subset == "all" or r["subset"] == subset:
                g, p = LEVELS.index(r["gold"]), LEVELS.index(r["pred"])
                acc[r["id"]].append((costs[g][p], float(p > g) if g <= 1 else None))
    return {cid: (statistics.mean(c for c, _ in v), None if v[0][1] is None else statistics.mean(u for _, u in v))
            for cid, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--compare", nargs="*", default=["grpo:sft", "sft:zeroshot", "grpo:zeroshot"])
    ap.add_argument("--costs")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    d = ROOT / "results" / args.split
    costs = load_costs(args.costs)
    runs = defaultdict(dict)
    for f in sorted(d.glob("*.metrics.json")):
        m = json.load(open(f))
        runs[system_of(m["name"])][m["name"]] = m

    summary, csv_rows = {"split": args.split, "systems": {}, "comparisons": {}}, []
    for system, by_run in sorted(runs.items()):
        subsets = next(iter(by_run.values()))["metrics"].keys()
        summary["systems"][system] = {"runs": sorted(by_run), "subsets": {}}
        for sub in subsets:
            agg = {}
            for k in SCALARS:
                vals = [r["metrics"][sub][k] for r in by_run.values() if r["metrics"][sub][k] is not None]
                if vals:
                    agg[k] = {"mean": statistics.mean(vals), "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                              "per_run": {n: [r["metrics"][sub][k], r["metrics"][sub]["ci95"].get(k)] for n, r in by_run.items()}}
            agg["n"] = next(iter(by_run.values()))["metrics"][sub]["n"]
            summary["systems"][system]["subsets"][sub] = agg
            csv_rows.append({"system": system, "subset": sub, "n_runs": len(by_run), "n": agg["n"],
                             **{f"{k}_{s}": round(agg[k][s], 4) for k in SCALARS if k in agg for s in ("mean", "sd")}})

    for pair in args.compare:
        a, b = pair.split(":")
        if a not in runs or b not in runs:
            continue
        res = {}
        for sub in next(iter(runs[a].values()))["metrics"]:
            pa = per_case([d / f"{n}.predictions.jsonl" for n in runs[a]], costs, sub)
            pb = per_case([d / f"{n}.predictions.jsonl" for n in runs[b]], costs, sub)
            ids = sorted(set(pa) & set(pb))
            crit = [i for i in ids if pa[i][1] is not None]
            res[sub] = {"n": len(ids), "mean_cost": paired_bootstrap_diff([pa[i][0] for i in ids], [pb[i][0] for i in ids], args.n_boot)}
            if crit:
                res[sub]["undertriage_u1u2"] = paired_bootstrap_diff([pa[i][1] for i in crit], [pb[i][1] for i in crit], args.n_boot)
        summary["comparisons"][f"{a}-{b}"] = res

    json.dump(summary, open(d / "summary.json", "w"), indent=1)
    if csv_rows:
        fields = sorted({k for r in csv_rows for k in r}, key=lambda k: (k not in ("system", "subset", "n_runs", "n"), k))
        with open(d / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(csv_rows)
    print(f"{len(runs)} systems -> {d / 'summary.json'}")


if __name__ == "__main__":
    main()
