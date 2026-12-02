"""Evaluation metrics + percentile bootstrap CI over cases.

Input rows: {"gold", "pred", "valid", "gold_alarm", "pred_alarm"} with pred in U1..U5. An output without any
recoverable urgency is scored as U5 (no triage = no urgency signal; the conservative worst case for safety) and
also counts against json_validity.
"""
import random
import statistics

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


PAIRED = ["mean_cost", "undertriage_u1u2", "overtriage_rate", "linear_weighted_kappa", "accuracy"]


def core_metrics(pairs, costs):
    """The metrics compared between systems, from (gold index, pred index) pairs; fast enough to bootstrap."""
    n = len(pairs)
    obs = [[0] * 5 for _ in range(5)]
    for g, p in pairs:
        obs[g][p] += 1
    rows, cols = [sum(obs[i]) for i in range(5)], [sum(obs[i][j] for i in range(5)) for j in range(5)]
    w = lambda i, j: abs(i - j) / 4  # noqa: E731  linear weights, as sklearn weights="linear"
    d_obs = sum(w(i, j) * obs[i][j] for i in range(5) for j in range(5)) / n
    d_exp = sum(w(i, j) * rows[i] * cols[j] for i in range(5) for j in range(5)) / (n * n)
    crit = [(g, p) for g, p in pairs if g <= 1]
    return {"mean_cost": sum(costs[g][p] for g, p in pairs) / n,
            "undertriage_u1u2": sum(p > g for g, p in crit) / len(crit) if crit else None,
            "overtriage_rate": sum(p < g for g, p in pairs) / n,
            "linear_weighted_kappa": 1 - d_obs / d_exp if d_exp else None,
            "accuracy": sum(g == p for g, p in pairs) / n}


def _ci(vals, alpha):
    vals = sorted(vals)
    return [vals[int(alpha / 2 * len(vals))], vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]]


def paired_bootstrap(runs_a, runs_b, costs, n_boot=1000, seed=0, alpha=0.05):
    """Paired case-level bootstrap of system a minus system b.

    runs_a / runs_b: one dict per seed, case id -> (gold index, pred index), all over the same case ids.
    Each resample draws case ids with replacement; every metric is computed per seed on the resample and averaged
    over the seeds of a system, so seed variance and case variance both enter the interval.
    For under-triage the relative change (a - b) / b is reported as well (plan: GRPO lowers it by >= 1/3).
    """
    ids = sorted(set.intersection(*(set(r) for r in runs_a + runs_b)))

    def sys_metrics(runs, sample):
        per_seed = [core_metrics([r[i] for i in sample], costs) for r in runs]
        return {k: statistics.mean(m[k] for m in per_seed) if all(m[k] is not None for m in per_seed) else None
                for k in PAIRED}

    point_a, point_b = sys_metrics(runs_a, ids), sys_metrics(runs_b, ids)
    rng = random.Random(seed)
    diffs, rels = {k: [] for k in PAIRED}, []
    for _ in range(n_boot):
        sample = [ids[rng.randrange(len(ids))] for _ in ids]
        a, b = sys_metrics(runs_a, sample), sys_metrics(runs_b, sample)
        for k in PAIRED:
            if a[k] is not None and b[k] is not None:
                diffs[k].append(a[k] - b[k])
        if a["undertriage_u1u2"] is not None and b["undertriage_u1u2"]:
            rels.append(a["undertriage_u1u2"] / b["undertriage_u1u2"] - 1)
    out = {"n": len(ids), "n_runs": [len(runs_a), len(runs_b)]}
    for k in PAIRED:
        if point_a[k] is None or point_b[k] is None or not diffs[k]:
            out[k] = None
            continue
        d = diffs[k]
        out[k] = {"a": point_a[k], "b": point_b[k], "diff": point_a[k] - point_b[k], "ci": _ci(d, alpha),
                  "p_two_sided": min(1.0, 2 * min(sum(x <= 0 for x in d), sum(x >= 0 for x in d)) / len(d))}
    u = out["undertriage_u1u2"]
    if u and point_b["undertriage_u1u2"]:
        u["relative_change"] = u["diff"] / point_b["undertriage_u1u2"]
        u["relative_change_ci"] = _ci(rels, alpha) if rels else None
    return out
