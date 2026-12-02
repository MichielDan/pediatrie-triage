"""GRPO reward: -cost matrix (asymmetric, under-triage of U1-U2 heavy) + alarm-symptom bonus + valid-JSON reward.

All three components work on the strict parse (triage_task.parse_output):
  cost    = -COSTS[gold][pred] / max(COSTS)     in [-1, 0]; unparsable output = -1 (as bad as U1 -> U5)
  alarm   = F1(predicted codes, gold codes)     in [0, 1]; both empty = 1; unparsable = 0
  format  = 1 if strictly valid JSON else 0
Default weights (train_grpo.py --reward-weights): 1.0, 0.25, 0.25.
The cost matrix is a parameter (rows = gold U1..U5, cols = predicted U1..U5). Resolution order (cost_source):
  1. --costs <file>: a JSON 5x5 list, or a dict with key "costs"
  2. data/reviewed/cost_matrix.json: the matrix approved by the pediatrician (written by process_reviews.py)
  3. COSTS in build_workbooks.py: our proposal, sent to the pediatrician for approval
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from triage_task import LEVELS, ROOT, parse_output  # noqa: E402

REVIEWED_COSTS = ROOT / "data/reviewed/cost_matrix.json"
PROPOSAL = "proposal (build_workbooks.COSTS)"


def cost_source(path=None):
    if path:
        return str(path)
    return str(REVIEWED_COSTS.relative_to(ROOT)) if REVIEWED_COSTS.exists() else PROPOSAL


def load_costs(path=None):
    src = cost_source(path)
    if src == PROPOSAL:
        from build_workbooks import COSTS
        costs = COSTS
    else:
        costs = json.load(open(ROOT / src))
        costs = costs["costs"] if isinstance(costs, dict) else costs
    assert len(costs) == 5 and all(len(r) == 5 for r in costs), "cost matrix must be 5x5"
    assert all(costs[i][i] == 0 for i in range(5)), "diagonal must be 0"
    return costs


def cost_reward(text, gold, costs):
    p = parse_output(text)
    if p is None:
        return -1.0
    worst = max(max(r) for r in costs)
    return -costs[LEVELS.index(gold)][LEVELS.index(p["urgentie"])] / worst


def alarm_f1(pred, gold):
    pred, gold = set(pred), set(gold)
    if not pred and not gold:
        return 1.0
    tp = len(pred & gold)
    return 2 * tp / (len(pred) + len(gold))


def alarm_reward(text, gold_codes):
    p = parse_output(text)
    return 0.0 if p is None else alarm_f1(p["alarmsymptomen"], gold_codes)


def format_reward(text):
    return 1.0 if parse_output(text) is not None else 0.0


def _text(c):
    return c if isinstance(c, str) else c[-1]["content"]  # TRL passes strings or conversational message lists


def trl_reward_funcs(costs):
    """Reward callables in the TRL GRPOTrainer signature; dataset columns 'urgentie' and 'alarm' arrive as kwargs."""
    def cost(prompts, completions, urgentie, **kw):
        return [cost_reward(_text(c), g, costs) for c, g in zip(completions, urgentie)]

    def alarm(prompts, completions, alarm, **kw):
        return [alarm_reward(_text(c), g) for c, g in zip(completions, alarm)]

    def json_format(prompts, completions, **kw):
        return [format_reward(_text(c)) for c in completions]

    return [cost, alarm, json_format]
