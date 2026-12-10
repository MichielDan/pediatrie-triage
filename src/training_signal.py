"""Summarise the GRPO training signal of one run name from its TRL logs (runs/<name>/seed*/live.jsonl).

    python src/training_signal.py --name grpo        -> results/silver_val/grpo_training_signal.json
    python src/training_signal.py --name grpo_v2_1ep -> results/silver_val/grpo_v2_1ep_training_signal.json

Rewards are on the training prompts, logged every 5 steps. The cost reward is -COSTS[gold][pred]/100 (0 = always
correct); frac_reward_zero_std is the share of prompt groups whose 8 answers all got the same total reward (no
learning signal); kl is the KL to the reference model, logged only when beta > 0.

With --scale-rewards batch, TRL's frac_reward_zero_std checks the sd of the whole batch, not of each prompt group, so
it is not comparable with the group-scaled main run. `sampled_groups` is comparable: it recomputes per-group numbers
from the completions TRL saves at every logged step (completions/*.parquet, 2 prompts x 8 answers per step):
frac_zero_sd_total = groups whose 8 weighted total rewards are equal, frac_cost_varies = groups whose 8 answers do
not all get the same cost reward (i.e. the urgency decision itself gives a learning signal).
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SERIES = {"cost_reward_mean": "rewards/cost/mean", "alarm_reward_mean": "rewards/alarm/mean",
          "format_reward_mean": "rewards/json_format/mean", "frac_reward_zero_std": "frac_reward_zero_std",
          "reward_std": "reward_std", "mean_completion_length": "completions/mean_length", "kl": "kl"}


def summarise(live: Path) -> dict:
    logs = [r for r in map(json.loads, live.read_text().splitlines()) if r.get("event") == "log"]
    out = {"logged_steps": [r["step"] for r in logs]}
    for key, src in SERIES.items():
        if all(src in r for r in logs):
            out[key] = [round(r[src], 4) for r in logs]
    cost, zero = out["cost_reward_mean"], out["frac_reward_zero_std"]
    out["summary"] = {"cost_reward_first_last": [cost[0], cost[-1]],
                      "cost_reward_mean_over_run": round(sum(cost) / len(cost), 4),
                      "frac_reward_zero_std_first_last": [zero[0], zero[-1]],
                      "frac_reward_zero_std_max": max(zero)}
    if "kl" in out:
        out["summary"]["kl_first_last"] = [out["kl"][0], out["kl"][-1]]
    parquets = sorted((live.parent / "completions").glob("*.parquet"))
    if parquets:
        w = json.loads((live.parent / "train_info.json").read_text())["args"]["reward_weights"]
        n = n_zero = n_varies = 0
        for f in parquets:
            d = pd.read_parquet(f)
            d["total"] = w[0] * d["cost"] + w[1] * d["alarm"] + w[2] * d["json_format"]
            for _, g in d.groupby("prompt", sort=False):
                n += 1
                n_zero += bool(g["total"].max() - g["total"].min() < 1e-6)
                n_varies += bool(g["cost"].nunique() > 1)
        out["sampled_groups"] = {"n_groups": n, "frac_zero_sd_total": round(n_zero / n, 4),
                                 "frac_cost_varies": round(n_varies / n, 4)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="grpo", help="GRPO run name: runs/<name>/seed*/live.jsonl")
    ap.add_argument("--out", help="default results/silver_val/<name>_training_signal.json")
    args = ap.parse_args()
    lives = sorted((ROOT / "runs" / args.name).glob("seed*/live.jsonl"))
    if not lives:
        raise SystemExit(f"no runs/{args.name}/seed*/live.jsonl")
    res = {"source": f"runs/{args.name}/seed*/live.jsonl (TRL GRPOTrainer logs, every 5 steps)",
           "note": "rewards on training prompts; cost reward = -COSTS[gold][pred]/100, 0 = always correct",
           "seeds": {p.parent.name: summarise(p) for p in lives}}
    out = Path(args.out) if args.out else ROOT / f"results/silver_val/{args.name}_training_signal.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


if __name__ == "__main__":
    main()
