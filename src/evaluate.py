"""Generate predictions for one system on one split and score them.

Usage:
  python src/evaluate.py --model runs/grpo/seed1 --name grpo_s1 --split silver_val
  python src/evaluate.py --model Qwen/Qwen3.5-0.8B --name zeroshot --split dev
  python src/evaluate.py --model Qwen/Qwen3-8B --load-4bit --name ref8b4bit --split test --final
  python src/evaluate.py --rescore --name grpo_s1 --split test --final     # score existing predictions only
  python src/evaluate.py --model runs/grpo/seed1 --name grpo_s1 --split test --final --predict-only
                                       # all 200 test cases, no gold needed; score later with --rescore
--model is an HF id (zero-shot) or a run directory with stack.json. Greedy decoding, same prompt for all systems.
Outputs results/<split>/<name>.predictions.jsonl and <name>.metrics.json; metrics per subset
(test: all / blind50 / assisted150), each with a bootstrap 95% CI.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import bootstrap_ci, score  # noqa: E402
from reward import cost_source, load_costs  # noqa: E402
from triage_task import PROMPT_VERSION, ROOT, lenient_urgency, load_eval_split, parse_output, render_prompt  # noqa: E402


def generate(model_or_run, cases, load_4bit, batch_size, max_new_tokens):
    import torch
    from modeling import load_for_inference
    model, tok, base = load_for_inference(model_or_run, load_4bit)
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(cases), batch_size):
        chunk = cases[i:i + batch_size]
        enc = tok([render_prompt(tok, c["leeftijd"], c["bericht"]) for c in chunk], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"{min(i + batch_size, len(cases))}/{len(cases)}", flush=True)
    return outs, base


def to_row(case, raw):
    p = parse_output(raw)
    urg = p["urgentie"] if p else lenient_urgency(raw)
    return {"id": case["id"], "subset": case["subset"], "gold": case["urgentie"], "gold_alarm": case["alarm"],
            "raw": raw, "valid": p is not None, "pred_recovered": urg is not None,
            "pred": urg or "U5", "pred_alarm": p["alarmsymptomen"] if p else []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", required=True, choices=["silver_val", "dev", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--allow-unreviewed-dev", action="store_true", help="dev gold = AI proposal (before review)")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--costs")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--predict-only", action="store_true", help="write predictions for every case, no scoring")
    args = ap.parse_args()
    if args.predict_only and args.rescore:
        sys.exit("--predict-only and --rescore exclude each other")
    cases, skipped = load_eval_split(args.split, args.final, args.allow_unreviewed_dev, labels=not args.predict_only)
    out_dir = ROOT / "results" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"{args.name}.predictions.jsonl"

    info = {}
    if args.rescore:
        old = [json.loads(line) for line in open(pred_path)]
        raw_by_id = {r["id"]: r["raw"] for r in old}
        missing = [c["id"] for c in cases if c["id"] not in raw_by_id]
        if missing:
            sys.exit(f"{pred_path} has no prediction for {len(missing)} labelled cases: rerun without --rescore")
        rows = [to_row(c, raw_by_id[c["id"]]) for c in cases]
        # keep every prediction, with the current gold (None = no label yet), so a later rescore still finds them all
        by_id = {r["id"]: r for r in rows}
        with open(pred_path, "w") as f:
            for r in old:
                out = by_id.get(r["id"]) or {**r, "gold": None, "gold_alarm": None}
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
    else:
        t0 = time.time()
        raws, base = generate(args.model, cases, args.load_4bit, args.batch_size, args.max_new_tokens)
        info = {"model": args.model, "base": base, "load_4bit": args.load_4bit, "seconds": round(time.time() - t0, 1)}
        rows = [to_row(c, r) for c, r in zip(cases, raws)]
        with open(pred_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if args.predict_only:
            json.dump({"name": args.name, "split": args.split, "prompt_version": PROMPT_VERSION, "generation": info},
                      open(out_dir / f"{args.name}.generation.json", "w"), indent=1)
            print(f"{args.name} on {args.split}: {len(rows)} predictions written, not scored (--predict-only)")
            return

    costs = load_costs(args.costs)
    subsets = {"all": rows}
    for s in sorted({r["subset"] for r in rows}):
        if len({r["subset"] for r in rows}) > 1:
            subsets[s] = [r for r in rows if r["subset"] == s]
    metrics = {k: {**score(v, costs), "ci95": bootstrap_ci(v, costs, args.n_boot)} for k, v in subsets.items()}
    meta_path = out_dir / f"{args.name}.metrics.json"
    gen_path = out_dir / f"{args.name}.generation.json"
    if args.rescore and meta_path.exists():
        info = json.load(open(meta_path)).get("generation", {})
    elif args.rescore and gen_path.exists():
        info = json.load(open(gen_path)).get("generation", {})
    json.dump({"name": args.name, "split": args.split, "prompt_version": PROMPT_VERSION, "costs": costs,
               "cost_source": cost_source(args.costs),
               "skipped_gold": skipped, "n_unrecoverable_pred": sum(not r["pred_recovered"] for r in rows),
               "unrecoverable_policy": "scored as U5", "generation": info, "metrics": metrics},
              open(meta_path, "w"), indent=1)
    m = metrics["all"]
    print(f"{args.name} on {args.split}: acc {m['accuracy']:.3f}  cost {m['mean_cost']:.2f}  "
          f"under-U1U2 {m['undertriage_u1u2']}  json {m['json_validity']:.3f}")


if __name__ == "__main__":
    main()
