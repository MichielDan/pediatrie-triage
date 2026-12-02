"""Unit tests for the GRPO reward and the output parser. Run: python -m pytest tests/"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reward import alarm_f1, alarm_reward, cost_reward, format_reward, load_costs, trl_reward_funcs  # noqa: E402
from triage_task import parse_output  # noqa: E402

from build_workbooks import COSTS  # noqa: E402  the proposal, independent of a reviewed matrix


def out(urg="U2", alarms=("A09",), mot="Koorts bij jonge zuigeling."):
    return json.dumps({"urgentie": urg, "alarmsymptomen": list(alarms), "motivering": mot}, ensure_ascii=False)


def test_default_costs_are_the_workbook_proposal():
    assert COSTS[0] == [0, 40, 70, 90, 100] and all(COSTS[i][i] == 0 for i in range(5))


def test_correct_answer_has_zero_cost():
    for u in ["U1", "U2", "U3", "U4", "U5"]:
        assert cost_reward(out(u), u, COSTS) == 0.0


def test_undertriage_u1_is_worst_and_asymmetric():
    assert cost_reward(out("U5"), "U1", COSTS) == -1.0
    # predicting less urgent than gold costs more than the mirrored over-triage
    assert cost_reward(out("U3"), "U1", COSTS) < cost_reward(out("U1"), "U3", COSTS)
    assert cost_reward(out("U2"), "U1", COSTS) < cost_reward(out("U1"), "U2", COSTS)


def test_cost_reward_monotone_in_undertriage_distance():
    r = [cost_reward(out(p), "U1", COSTS) for p in ["U1", "U2", "U3", "U4", "U5"]]
    assert r == sorted(r, reverse=True)


def test_invalid_output_gets_maximal_penalty_and_no_bonus():
    for bad in ["", "U2", "{'urgentie': 'U2'}", out("U6"), out(alarms=["A99"]), out(mot=""),
                json.dumps({"urgentie": "U2", "alarmsymptomen": []}), out() + " extra"]:
        assert parse_output(bad) is None, bad
        assert cost_reward(bad, "U2", COSTS) == -1.0
        assert alarm_reward(bad, ["A09"]) == 0.0
        assert format_reward(bad) == 0.0


def test_tolerates_fence_and_empty_think_block():
    assert parse_output("```json\n" + out() + "\n```") is not None
    assert parse_output("<think>\n\n</think>\n\n" + out()) is not None
    assert format_reward(out()) == 1.0


def test_alarm_f1():
    assert alarm_f1([], []) == 1.0
    assert alarm_f1(["A01"], []) == 0.0
    assert alarm_f1(["A01", "A02"], ["A01"]) == pytest.approx(2 / 3)
    assert alarm_reward(out(alarms=["A09", "A09"]), ["A09"]) == 1.0  # duplicates do not inflate


def test_custom_cost_matrix(tmp_path):
    m = [[0, 1, 1, 1, 1]] + [[1] * i + [0] + [1] * (4 - i) for i in range(1, 5)]
    p = tmp_path / "c.json"
    p.write_text(json.dumps(m))
    assert cost_reward(out("U5"), "U1", load_costs(p)) == -1.0
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([[1] * 5] * 5))
    with pytest.raises(AssertionError):
        load_costs(bad)


def test_trl_signature_strings_and_conversational():
    cost, alarm, fmt = trl_reward_funcs(COSTS)
    comps = [out("U1", ["A01"]), "kapot"]
    assert cost(["p", "p"], comps, urgentie=["U1", "U1"]) == [0.0, -1.0]
    assert alarm(["p", "p"], comps, alarm=[["A01"], ["A01"]]) == [1.0, 0.0]
    conv = [[{"role": "assistant", "content": out("U1", ["A01"])}]]
    assert fmt(["p"], conv) == [1.0]
