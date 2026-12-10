"""Fake pipeline for `python cli.py --demo`: prints what main.py prints and writes live.jsonl / metrics files,
without importing torch or loading any model. Used to try the dashboard safely.

Usage: python src/demo_run.py <demo root> [--speed 1.0]
"""
import json
import math
import random
import sys
import time
from pathlib import Path


def say(*a):
    print(*a, flush=True)


def train(root, stage, seed, steps, speed):
    out = root / f"runs/{stage}/seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    live = out / "live.jsonl"
    live.write_text("")
    say(f"+ python src/train_{stage}.py --seed {seed} --out {out}")
    rec = lambda **r: open(live, "a").write(json.dumps({"t": time.time(), "stage": stage, "seed": seed, **r}) + "\n")  # noqa: E731
    rec(event="begin", max_steps=steps)
    say(f"  0%|  | 0/{steps} [00:00<?, ?it/s]")
    for step in range(1, steps + 1):
        time.sleep(0.15 / speed)
        x = step / steps
        if step % 2:
            continue
        if stage == "sft":
            rec(event="log", step=step, max_steps=steps, loss=2.6 * math.exp(-3 * x) + 0.35 + random.gauss(0, .04),
                grad_norm=1.5 - x + random.random() * .3, learning_rate=2e-4 * math.cos(x * math.pi / 2))
            if step % 20 == 0:
                rec(event="log", step=step, max_steps=steps, eval_loss=0.9 * math.exp(-2 * x) + 0.45)
        else:
            c, a, f = -1.2 + x + random.gauss(0, .1), .1 + .2 * x, .7 + .28 * x
            rec(event="log", step=step, max_steps=steps, reward=c + .25 * a + .25 * f,
                **{"rewards/cost/mean": c, "rewards/alarm/mean": a, "rewards/json_format/mean": f,
                   "completions/mean_length": 140 - 30 * x, "kl": .02 * x, "loss": random.gauss(0, .01)})
        say(f"{step * 100 // steps:3d}%|  | {step}/{steps} [00:01<00:01, 0.15s/it]")
    rec(event="end", step=steps, max_steps=steps)


def evaluate(root, name, quality, speed):
    say(f"+ python src/evaluate.py --model x --name {name} --split silver_val")
    n = 103
    for i in range(8, n + 8, 8):
        time.sleep(0.1 / speed)
        say(f"{min(i, n)}/{n}")
    d = root / "results/silver_val"
    d.mkdir(parents=True, exist_ok=True)
    q = quality + random.gauss(0, .02)
    json.dump({"name": name, "metrics": {"all": {
        "n": n, "accuracy": q, "linear_weighted_kappa": q + .1, "macro_f1": q - .03, "mean_cost": 3 * (1 - q),
        "undertriage_u1u2": max(0, .5 - q / 2), "json_validity": min(1, q + .3)}}}, open(d / f"{name}.metrics.json", "w"))


def main():
    root = Path(sys.argv[1])
    speed = float(sys.argv[sys.argv.index("--speed") + 1]) if "--speed" in sys.argv else 1.0
    say("PLAN " + json.dumps([{"kind": "split"}, {"kind": "sft", "seed": 1}, {"kind": "grpo", "seed": 1},
                              *[{"kind": "eval", "name": n, "split": "silver_val"} for n in ("zeroshot", "sft_s1", "grpo_s1")],
                              {"kind": "aggregate", "split": "silver_val"}]))
    say("+ python src/make_dev_split.py")
    time.sleep(.3 / speed)
    train(root, "sft", 1, 60, speed)
    train(root, "grpo", 1, 40, speed)
    evaluate(root, "zeroshot", .32, speed)
    evaluate(root, "sft_s1", .55, speed)
    evaluate(root, "grpo_s1", .61, speed)
    say("+ python src/aggregate.py --split silver_val")
    say("demo finished")


if __name__ == "__main__":
    main()
