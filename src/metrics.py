"""Evaluation metrics + percentile bootstrap CI over cases.

Input rows: {"gold", "pred", "valid", "gold_alarm", "pred_alarm"} with pred in U1..U5. An output without any
recoverable urgency is scored as U5 (no triage = no urgency signal; the conservative worst case for safety) and
also counts against json_validity.
"""
import random

from sklearn.metrics import cohen_kappa_score, f1_score

LEVELS = ["U1", "U2", "U3", "U4", "U5"]
SCALARS = ["accuracy", "linear_weighted_kappa", "macro_f1", "mean_cost", "undertriage_u1u2", "undertriage_rate",
           "overtriage_rate", "alarm_precision", "alarm_recall", "alarm_f1", "json_validity"]


def score(rows, costs):
    n = len(rows)
    g = [LEVELS.index(r["gold"]) for r in rows]
    p = [LEVELS.index(r["pred"]) for r in rows]
    crit = [(gi, pi) for gi, pi in zip(g, p) if gi <= 1]
    alarm_rows = [r for r in rows if r["gold_alarm"] is not None]
    tp = sum(len(set(r["pred_alarm"]) & set(r["gold_alarm"])) for r in alarm_rows)
    npred = sum(len(r["pred_alarm"]) for r in alarm_rows)
    ngold = sum(len(r["gold_alarm"]) for r in alarm_rows)
    one_class = len(set(g) | set(p)) < 2
    return {
        "n": n,
        "accuracy": sum(a == b for a, b in zip(g, p)) / n,
        "linear_weighted_kappa": None if one_class else cohen_kappa_score(g, p, labels=range(5), weights="linear"),
        "macro_f1": f1_score(g, p, labels=range(5), average="macro", zero_division=0),
        "mean_cost": sum(costs[a][b] for a, b in zip(g, p)) / n,
        # share of gold-U1/U2 cases predicted less urgent than gold (the safety-critical error)
        "undertriage_u1u2": (sum(b > a for a, b in crit) / len(crit)) if crit else None,
        "n_gold_u1u2": len(crit),
        "undertriage_rate": sum(b > a for a, b in zip(g, p)) / n,
        "overtriage_rate": sum(b < a for a, b in zip(g, p)) / n,
        "alarm_precision": tp / npred if npred else None,
        "alarm_recall": tp / ngold if ngold else None,
        "alarm_f1": 2 * tp / (npred + ngold) if npred + ngold else None,
        "n_alarm_cases": len(alarm_rows),
        "json_validity": sum(r["valid"] for r in rows) / n,
        "confusion": [[sum(a == i and b == j for a, b in zip(g, p)) for j in range(5)] for i in range(5)],
    }


def bootstrap_ci(rows, costs, n_boot=1000, seed=0, alpha=0.05):
    rng = random.Random(seed)
    samples = {k: [] for k in SCALARS}
    for _ in range(n_boot):
        s = score([rows[rng.randrange(len(rows))] for _ in rows], costs)
        for k in SCALARS:
            if s[k] is not None:
                samples[k].append(s[k])
    out = {}
    for k, v in samples.items():
        if v:
            v.sort()
            out[k] = [v[int(alpha / 2 * len(v))], v[min(len(v) - 1, int((1 - alpha / 2) * len(v)))]]
    return out


def paired_bootstrap_diff(per_case_a, per_case_b, n_boot=1000, seed=0, alpha=0.05):
    """Mean difference a - b of a per-case quantity (same case order) with a percentile CI."""
    rng = random.Random(seed)
    d = [x - y for x, y in zip(per_case_a, per_case_b)]
    means = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n_boot))
    return {"mean_diff": sum(d) / len(d), "ci": [means[int(alpha / 2 * n_boot)], means[int((1 - alpha / 2) * n_boot) - 1]],
            "p_two_sided": min(1.0, 2 * min(sum(m <= 0 for m in means), sum(m >= 0 for m in means)) / n_boot)}
