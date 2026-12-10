"""Main script: split -> SFT (3 seeds) -> GRPO from SFT (3 seeds) -> zero-shot baselines -> evaluation -> aggregate.

Usage:
  python main.py                                   # everything, evaluated on silver_val (+ dev once reviewed)
  python main.py --stages sft grpo --seeds 1       # a subset of stages / seeds
  python main.py --stages eval aggregate --final   # final run: adds the test set
  python main.py --stages zeroshot eval --final --predict-only   # test predictions now (GPU), no gold needed;
                                                   # the same command without --predict-only later only rescores (CPU)
  python main.py --sft-name sft_1ep --sft-args "--epochs 1" --grpo-name grpo_v2_1ep --grpo-args "--beta 0.04"
                                                   # a variant under its own names: runs/<name>/seed<n>, <name>_s<n>
GRPO only runs once data/reviewed/cost_matrix.json (pediatrician-approved) exists, unless --proposal-costs.
Each stage calls one script in src/ (see their docstrings); stages are skipped when their output already exists
unless --force. Approximate times on one 24 GB GPU are listed in TIMES below (to be updated after the first run).
"""
import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
from reward import PROPOSAL, cost_source  # noqa: E402
BASE = "Qwen/Qwen3.5-0.8B"  # trains on a Mac; the original plan used Qwen/Qwen3-1.7B (pass --base to switch)
REFERENCE = "Qwen/Qwen3-8B"  # <=8B, 4-bit, zero-shot reference
STAGES = ["split", "sft", "grpo", "zeroshot", "eval", "aggregate"]
# measured on Kaggle T4 (16 GB, fp16), full run 8-9/12/2026, Qwen3.5-0.8B, two jobs per 2xT4 machine (one per GPU):
# SFT stage 57-59 min per seed (3 epochs, 177 steps, incl. download/setup + eval), GRPO stage 3 h 45 - 3 h 58 per seed
# (1 epoch, 117 steps of 64 answers, incl. eval), zero-shot base + Qwen3-8B 4-bit reference 12 min (incl. download)
TIMES = {"sft": "~1 h per seed incl. eval (3 epochs, T4)", "grpo": "~3.8 h per seed incl. eval (1 epoch, T4)",
         "eval": "~2 min per system on silver_val (103), ~4-5 min on test (200), T4; zero-shot + 8B ref ~12 min"}


def run(*args):
    cmd = [sys.executable, *map(str, args)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--final", action="store_true", help="also evaluate on the test set")
    ap.add_argument("--predict-only", action="store_true",
                    help="with --final: write test predictions without scoring (gold not needed yet), no aggregate")
    ap.add_argument("--dev", action="store_true", help="also evaluate on dev (needs data/reviewed/dev_reviewed.json)")
    ap.add_argument("--costs", help="JSON 5x5 cost matrix (default: data/reviewed/cost_matrix.json, see reward.py)")
    ap.add_argument("--proposal-costs", action="store_true",
                    help="allow GRPO with our own proposal matrix before the pediatrician approved one")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--base", default=BASE, help=f"base model to fine-tune and zero-shot (default {BASE})")
    ap.add_argument("--no-reference", action="store_true", help="skip the <=8B 4-bit reference (CUDA only)")
    ap.add_argument("--sft-args", default="", help='extra options for src/train_sft.py, e.g. "--batch 1"')
    ap.add_argument("--grpo-args", default="", help='extra options for src/train_grpo.py, e.g. "--num-generations 4"')
    ap.add_argument("--eval-args", default="", help='extra options for src/evaluate.py, e.g. "--batch-size 4"')
    ap.add_argument("--sft-name", default="sft", help="SFT run name: runs/<name>/seed<n>, results <name>_s<n>")
    ap.add_argument("--grpo-name", default="grpo", help="GRPO run name: runs/<name>/seed<n>, results <name>_s<n>")
    args = ap.parse_args()
    for n in (args.sft_name, args.grpo_name):
        if not re.fullmatch(r"[a-z][a-z0-9_]*", n) or re.search(r"_s\d+$", n):
            sys.exit(f"run name {n!r}: use lowercase letters, digits and _, not ending in _s<digits>")
    extra = {st: shlex.split(getattr(args, f"{st}_args")) for st in ("sft", "grpo", "eval")}
    splits = ["silver_val"] + (["dev"] if args.dev else []) + (["test"] if args.final else [])
    cost_args = ["--costs", args.costs] if args.costs else []
    done = lambda p: p.exists() and not args.force  # noqa: E731

    jobs = []  # planned in full first, so the CLI can show the whole roadmap with time estimates

    def job(kind, *cmd, **info):
        jobs.append({"kind": kind, **info, "cmd": [str(c) for c in cmd]})

    if "split" in args.stages and not done(ROOT / "data/train/sft_split.json"):
        job("split", SRC / "make_dev_split.py")
    if "grpo" in args.stages and not args.costs and cost_source() == PROPOSAL and not args.proposal_costs:
        print("SKIPPING GRPO: no cost matrix approved by the pediatrician yet (plan). Run src/process_reviews.py "
              "--costs-only first, or pass --proposal-costs (report it; rerun GRPO if the matrix changes).", flush=True)
        args.stages = [s for s in args.stages if s != "grpo"]
    for seed in args.seeds:
        sft, grpo = ROOT / f"runs/{args.sft_name}/seed{seed}", ROOT / f"runs/{args.grpo_name}/seed{seed}"
        if "sft" in args.stages and not done(sft / "stack.json"):
            job("sft", SRC / "train_sft.py", "--seed", seed, "--model", args.base, "--out", sft, *extra["sft"], seed=seed)
        if "grpo" in args.stages and not done(grpo / "stack.json"):
            job("grpo", SRC / "train_grpo.py", "--seed", seed, "--sft", sft, "--out", grpo, *cost_args, *extra["grpo"],
                seed=seed)

    systems = []
    if "zeroshot" in args.stages:
        systems += [(args.base, "zeroshot", [])] + ([] if args.no_reference else [(REFERENCE, "ref8b4bit", ["--load-4bit"])])
    if "eval" in args.stages:
        for seed in args.seeds:
            systems += [(ROOT / f"runs/{args.sft_name}/seed{seed}", f"{args.sft_name}_s{seed}", [])]
            if "grpo" in args.stages or (ROOT / f"runs/{args.grpo_name}/seed{seed}/stack.json").exists():
                systems += [(ROOT / f"runs/{args.grpo_name}/seed{seed}", f"{args.grpo_name}_s{seed}", [])]
    if args.predict_only and not args.final:
        sys.exit("--predict-only needs --final (it is for the test set)")
    for split in splits:
        test = split == "test"
        for model, name, flags in systems:
            res = ROOT / f"results/{split}"
            if test and args.predict_only:
                if not done(res / f"{name}.predictions.jsonl"):
                    job("eval", SRC / "evaluate.py", "--model", model, "--name", name, "--split", split, *flags,
                        "--final", "--predict-only", *extra["eval"], name=name, split=split)
            elif test and not args.force and (res / f"{name}.predictions.jsonl").exists():
                job("eval", SRC / "evaluate.py", "--rescore", "--name", name, "--split", split, *cost_args, "--final",
                    name=name, split=split)  # predictions made earlier: score against the current gold (CPU)
            elif not done(res / f"{name}.metrics.json"):
                job("eval", SRC / "evaluate.py", "--model", model, "--name", name, "--split", split, *flags, *cost_args,
                    *(["--final"] if test else []), *extra["eval"], name=name, split=split)
        if "aggregate" in args.stages and not (test and args.predict_only):
            job("aggregate", SRC / "aggregate.py", "--split", split, *cost_args, split=split)

    print("PLAN " + json.dumps([{k: v for k, v in j.items() if k != "cmd"} for j in jobs]), flush=True)
    for j in jobs:
        run(*j["cmd"])

if __name__ == "__main__":
    main()
