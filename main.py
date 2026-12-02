"""Main script: split -> SFT (3 seeds) -> GRPO from SFT (3 seeds) -> zero-shot baselines -> evaluation -> aggregate.

Usage:
  python main.py                                   # everything, evaluated on silver_val (+ dev once reviewed)
  python main.py --stages sft grpo --seeds 1       # a subset of stages / seeds
  python main.py --stages eval aggregate --final   # final run: adds the test set
GRPO only runs once data/reviewed/cost_matrix.json (pediatrician-approved) exists, unless --proposal-costs.
Each stage calls one script in src/ (see their docstrings); stages are skipped when their output already exists
unless --force. Approximate times on one 24 GB GPU are listed in TIMES below (to be updated after the first run).
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
from reward import PROPOSAL, cost_source  # noqa: E402
BASE = "Qwen/Qwen3-1.7B"
REFERENCE = "Qwen/Qwen3-8B"  # <=8B, 4-bit, zero-shot reference
STAGES = ["split", "sft", "grpo", "zeroshot", "eval", "aggregate"]
TIMES = {"sft": "estimate ~15 min per seed", "grpo": "estimate ~1.5-3 h per seed", "eval": "~2-5 min per system per split"}


def run(*args):
    cmd = [sys.executable, *map(str, args)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--final", action="store_true", help="also evaluate on the test set")
    ap.add_argument("--dev", action="store_true", help="also evaluate on dev (needs data/reviewed/dev_reviewed.json)")
    ap.add_argument("--costs", help="JSON 5x5 cost matrix (default: data/reviewed/cost_matrix.json, see reward.py)")
    ap.add_argument("--proposal-costs", action="store_true",
                    help="allow GRPO with our own proposal matrix before the pediatrician approved one")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    splits = ["silver_val"] + (["dev"] if args.dev else []) + (["test"] if args.final else [])
    cost_args = ["--costs", args.costs] if args.costs else []
    done = lambda p: p.exists() and not args.force  # noqa: E731

    if "split" in args.stages and not done(ROOT / "data/train/sft_split.json"):
        run(SRC / "make_dev_split.py")
    if "grpo" in args.stages and not args.costs and cost_source() == PROPOSAL and not args.proposal_costs:
        print("SKIPPING GRPO: no cost matrix approved by the pediatrician yet (plan). Run src/process_reviews.py "
              "--costs-only first, or pass --proposal-costs (report it; rerun GRPO if the matrix changes).", flush=True)
        args.stages = [s for s in args.stages if s != "grpo"]
    for seed in args.seeds:
        sft, grpo = ROOT / f"runs/sft/seed{seed}", ROOT / f"runs/grpo/seed{seed}"
        if "sft" in args.stages and not done(sft / "stack.json"):
            run(SRC / "train_sft.py", "--seed", seed, "--model", BASE, "--out", sft)
        if "grpo" in args.stages and not done(grpo / "stack.json"):
            run(SRC / "train_grpo.py", "--seed", seed, "--sft", sft, "--out", grpo, *cost_args)

    systems = []
    if "zeroshot" in args.stages:
        systems += [(BASE, "zeroshot", []), (REFERENCE, "ref8b4bit", ["--load-4bit"])]
    if "eval" in args.stages:
        for seed in args.seeds:
            systems += [(ROOT / f"runs/sft/seed{seed}", f"sft_s{seed}", [])]
            if (ROOT / f"runs/grpo/seed{seed}/stack.json").exists():
                systems += [(ROOT / f"runs/grpo/seed{seed}", f"grpo_s{seed}", [])]
    for split in splits:
        for model, name, extra in systems:
            if not done(ROOT / f"results/{split}/{name}.metrics.json"):
                run(SRC / "evaluate.py", "--model", model, "--name", name, "--split", split, *extra, *cost_args,
                    *(["--final"] if split == "test" else []))
        if "aggregate" in args.stages:
            run(SRC / "aggregate.py", "--split", split, *cost_args)


if __name__ == "__main__":
    main()
