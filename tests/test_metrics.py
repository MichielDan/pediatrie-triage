"""Unit tests for the evaluation metrics. Run: python -m pytest tests/"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metrics import bootstrap_ci, paired_bootstrap_diff, score  # noqa: E402
from reward import load_costs  # noqa: E402

COSTS = load_costs()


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


def test_paired_diff():
    r = paired_bootstrap_diff([1.0] * 20, [0.0] * 20, n_boot=200)
    assert r["mean_diff"] == 1.0 and r["ci"] == [1.0, 1.0] and r["p_two_sided"] == 0.0
