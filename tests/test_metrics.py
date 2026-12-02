"""Unit tests for the evaluation metrics. Run: python -m pytest tests/"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metrics import bootstrap_ci, core_metrics, paired_bootstrap, score  # noqa: E402

from build_workbooks import COSTS  # noqa: E402  the proposal, independent of a reviewed matrix


def row(g, p, ga=(), pa=(), valid=True):
    return {"gold": g, "pred": p, "gold_alarm": list(ga) if ga is not None else None, "pred_alarm": list(pa), "valid": valid}


def test_perfect():
    rows = [row(u, u) for u in ["U1", "U2", "U3", "U4", "U5"]]
    s = score(rows, COSTS)
    assert s["accuracy"] == 1 and s["linear_weighted_kappa"] == pytest.approx(1) and s["macro_f1"] == 1
    assert s["mean_cost"] == 0 and s["undertriage_u1u2"] == 0 and s["alarm_f1"] is None


def test_undertriage_and_cost():
    rows = [row("U1", "U3"), row("U2", "U1"), row("U2", "U2"), row("U5", "U4")]
    s = score(rows, COSTS)
    assert s["undertriage_u1u2"] == pytest.approx(1 / 3) and s["n_gold_u1u2"] == 3
    assert s["mean_cost"] == pytest.approx((70 + 5 + 0 + 5) / 4)
    assert s["undertriage_rate"] == 0.25 and s["overtriage_rate"] == 0.5
    assert s["confusion"][0][2] == 1


def test_alarm_micro_and_unknown_gold_excluded():
    rows = [row("U1", "U1", ["A01", "A02"], ["A01"]), row("U2", "U2", None, ["A05"]), row("U3", "U3", [], ["A03"])]
    s = score(rows, COSTS)
    assert s["n_alarm_cases"] == 2
    assert s["alarm_precision"] == 0.5 and s["alarm_recall"] == 0.5 and s["alarm_f1"] == 0.5


def test_kappa_matches_sklearn_definition():
    from sklearn.metrics import cohen_kappa_score
    g, p = ["U1", "U2", "U3", "U4", "U5", "U3"], ["U2", "U2", "U3", "U5", "U5", "U1"]
    idx = lambda xs: [int(x[1]) for x in xs]  # noqa: E731
    s = score([row(a, b) for a, b in zip(g, p)], COSTS)
    assert s["linear_weighted_kappa"] == pytest.approx(cohen_kappa_score(idx(g), idx(p), weights="linear"))


def test_bootstrap_contains_point_estimate():
    rows = [row("U1", "U1")] * 30 + [row("U1", "U3")] * 10 + [row("U4", "U4")] * 20
    ci = bootstrap_ci(rows, COSTS, n_boot=300)
    acc = score(rows, COSTS)["accuracy"]
    assert ci["accuracy"][0] <= acc <= ci["accuracy"][1]


def test_core_metrics_match_score():
    g, p = ["U1", "U2", "U3", "U4", "U5", "U3", "U1"], ["U2", "U2", "U3", "U5", "U5", "U1", "U1"]
    full = score([row(a, b) for a, b in zip(g, p)], COSTS)
    core = core_metrics([(int(a[1]) - 1, int(b[1]) - 1) for a, b in zip(g, p)], COSTS)
    for k, v in core.items():
        assert v == pytest.approx(full[k])


def test_paired_bootstrap_identical_systems():
    run = {f"c{i}": (i % 5, (i + 1) % 5) for i in range(40)}
    r = paired_bootstrap([run, run], [run], COSTS, n_boot=200)
    for k in ("mean_cost", "undertriage_u1u2", "linear_weighted_kappa"):
        assert r[k]["diff"] == 0 and r[k]["ci"] == [0, 0]
    assert r["undertriage_u1u2"]["relative_change"] == 0


def test_paired_bootstrap_less_undertriage():
    gold = {f"c{i}": i % 5 for i in range(50)}
    b = {c: (g, min(g + 1, 4)) for c, g in gold.items()}           # always one level too low
    a = {c: (g, g if g <= 1 else min(g + 1, 4)) for c, g in gold.items()}  # fixes U1-U2 only
    r = paired_bootstrap([a], [b], COSTS, n_boot=200)
    u = r["undertriage_u1u2"]
    assert u["a"] == 0 and u["b"] == 1 and u["diff"] == -1 and u["ci"] == [-1, -1]
    assert u["relative_change"] == -1 and r["mean_cost"]["diff"] < 0 and r["linear_weighted_kappa"]["diff"] > 0
