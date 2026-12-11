"""Agreement on the double-rated blind test cases: pediatrician 1 vs 2, and each system vs each pediatrician.

Same cases and same metric for every pair, so the model can be compared with the agreement between clinicians.
Reporting only: nothing here is used to choose a system or a setting.

Usage:
  python src/blind_agreement.py   # -> results/test/blind_agreement.json (test results stay out of git)
"""
import json
from pathlib import Path

from process_reviews import LEVELS, kappa_ci, linear_weighted_kappa

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = ["zeroshot", "ref8b4bit", "sft", "grpo", "grpo_v2"]


def scores(pairs):
    a, b = [x for x, _ in pairs], [y for _, y in pairs]
    return {"n": len(pairs), "kappa_w": linear_weighted_kappa(a, b, LEVELS), "kappa_w_ci95": kappa_ci(pairs),
            "exact": sum(x == y for x, y in pairs) / len(pairs),
            "within_one": sum(abs(LEVELS.index(x) - LEVELS.index(y)) <= 1 for x, y in pairs) / len(pairs)}


def main():
    reviewed = json.load(open(ROOT / "data/reviewed/test_reviewed.json"))
    # cases where both pediatricians gave U1-U5 (the set the inter-pediatrician kappa is computed on)
    ratings = {c: (r["independent"]["p1"]["urgentie"], r["independent"]["p2"]["urgentie"])
               for c, r in reviewed.items() if "independent" in r}
    ratings = {c: v for c, v in ratings.items() if v[0] in LEVELS and v[1] in LEVELS}
    out = {"n_cases": len(ratings), "p1_vs_p2": scores(list(ratings.values()))}
    for system in SYSTEMS:
        files = sorted((ROOT / "results/test").glob(f"{system}_s*.predictions.jsonl")) or \
            [ROOT / f"results/test/{system}.predictions.jsonl"]
        per_run = {}
        for f in files:
            pred = {r["id"]: r["pred"] for r in map(json.loads, open(f))}
            for who, i in (("p1", 0), ("p2", 1)):
                # an invalid answer counts as the least urgent level, as in the main evaluation's cost
                pairs = [(v[i], pred.get(c) if pred.get(c) in LEVELS else "U5") for c, v in ratings.items()]
                per_run.setdefault(who, []).append(scores(pairs))
        out[system] = {who: {"runs": len(runs), **{k: sum(r[k] for r in runs) / len(runs)
                                                    for k in ("kappa_w", "exact", "within_one")},
                             "per_run_kappa_w": [r["kappa_w"] for r in runs]}
                       for who, runs in per_run.items()}
    path = ROOT / "results/test/blind_agreement.json"
    json.dump(out, open(path, "w"), indent=1)
    print(f"{out['n_cases']} cases -> {path}")
    p = out["p1_vs_p2"]
    print(f"{'p1 vs p2':<12} kw {p['kappa_w']:.2f} exact {p['exact']:.2f} within-1 {p['within_one']:.2f}")
    for system in SYSTEMS:
        for who in ("p1", "p2"):
            s = out[system][who]
            print(f"{system + ' vs ' + who:<12} kw {s['kappa_w']:.2f} exact {s['exact']:.2f} "
                  f"within-1 {s['within_one']:.2f}  ({s['runs']} run(s))")


if __name__ == "__main__":
    main()
