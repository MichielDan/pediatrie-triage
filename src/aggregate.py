"""Aggregate evaluation results over seeds and compare systems with a paired bootstrap.

Usage: python src/aggregate.py --split test [--compare grpo:sft sft:zeroshot grpo:zeroshot]
System = metrics-file name without its `_s<seed>` suffix (sft_s1, sft_s2, sft_s3 -> sft). A side of --compare may also
be one run (grpo_v2_s1:sft_s1), for a single-seed run paired with the same seed's model.
Outputs results/<split>/summary.json, summary.csv (mean, sd over seeds per subset) and comparisons.csv.
Paired comparison per subset (metrics.paired_bootstrap): mean cost, U1-U2 under-triage (+ relative change),
over-triage, linear weighted kappa and accuracy, a minus b, with a case-level bootstrap CI over all seeds.
Plan checks: sft-zeroshot kappa diff > 0; grpo-sft under-triage diff CI < 0 with relative change <= -1/3,
kappa diff not clearly negative, over-triage diff small and positive.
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
from metrics import LEVELS, PAIRED, SCALARS, paired_bootstrap  # noqa: E402
from reward import load_costs  # noqa: E402
from triage_task import ROOT  # noqa: E402


def system_of(name):
    return re.sub(r"_s\d+$", "", name)


def load_runs(pred_files, subset):
    """One dict per seed: case id -> (gold index, pred index), restricted to the subset."""
    runs = []
    for f in pred_files:
        rows = [r for r in map(json.loads, open(f)) if (subset == "all" or r["subset"] == subset)
                and r["gold"] is not None]  # test: no gold yet (blind-50 before adjudication)
        runs.append({r["id"]: (LEVELS.index(r["gold"]), LEVELS.index(r["pred"])) for r in rows})
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    # pairs whose systems are missing are skipped; the grpo_v2* / sft_1ep pairs are the post-hoc GRPO variant
    ap.add_argument("--compare", nargs="*", default=["grpo:sft", "sft:zeroshot", "grpo:zeroshot",
                                                      "grpo_v2_1ep:sft_1ep", "grpo_v2_1ep:sft", "grpo_v2_1ep:grpo",
                                                      "sft_1ep:sft", "grpo_v2_s1:sft_s1", "grpo_v2_s1:grpo_s1",
                                                      "grpo_v2:sft", "grpo_v2:grpo"])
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

    def pick(x):
        """Run names of a system, or the one run x itself."""
        if x in runs:
            return list(runs[x])
        return [x] if x in runs.get(system_of(x), {}) else None

    for pair in args.compare:
        name_a, name_b = pair.split(":")
        a, b = pick(name_a), pick(name_b)
        if not a or not b:
            continue
        res = {}
        for sub in runs[system_of(a[0])][a[0]]["metrics"]:
            res[sub] = paired_bootstrap(load_runs([d / f"{n}.predictions.jsonl" for n in a], sub),
                                        load_runs([d / f"{n}.predictions.jsonl" for n in b], sub), costs, args.n_boot)
        summary["comparisons"][f"{name_a}-{name_b}"] = res

    json.dump(summary, open(d / "summary.json", "w"), indent=1)
    if csv_rows:
        fields = sorted({k for r in csv_rows for k in r}, key=lambda k: (k not in ("system", "subset", "n_runs", "n"), k))
        with open(d / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(csv_rows)
    with open(d / "comparisons.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "subset", "metric", "a", "b", "diff", "ci_low", "ci_high", "p_two_sided",
                    "relative_change", "rel_ci_low", "rel_ci_high"])
        for pair, by_sub in summary["comparisons"].items():
            for sub, res in by_sub.items():
                for k in PAIRED:
                    m = res[k]
                    if m:
                        rel = m.get("relative_change_ci") or [None, None]
                        w.writerow([pair, sub, k, *(round(m[x], 4) for x in ("a", "b", "diff")), *(round(c, 4) for c in m["ci"]),
                                    round(m["p_two_sided"], 4), *(None if v is None else round(v, 4)
                                                                  for v in (m.get("relative_change"), *rel))])
    print(f"{len(runs)} systems -> {d / 'summary.json'}, {d / 'comparisons.csv'}")


if __name__ == "__main__":
    main()
