"""Generate (stage gen) or blindly label (stage label) training vignettes with open-weights LLMs via
Hugging Face Inference Providers.

gen:   one raw record per plan slot -> data/train/raw/generations.jsonl
label: one raw record per successful generation, labelled WITHOUT the target urgency -> data/train/raw/labels.jsonl
Both are resumable: slots already present without error are skipped.
Every record stores model, provider, prompt version, sampling parameters, timestamps and the raw response text,
so provenance comes from the run itself. Needs `hf auth login` (token with Inference Providers permission).

  python src/generate_train.py --limit 5                 # smoke test
  python src/generate_train.py                           # all remaining slots
  python src/generate_train.py --stage label             # blind labels for all generations
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, InferenceClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_prompt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STAGES = {  # default output, model and sampling per stage; generator and labeller are deliberately different models
    "gen": {"out": ROOT / "data/train/raw/generations.jsonl", "model": "google/gemma-3-27b-it",
            "sampling": {"temperature": 0.9, "top_p": 0.95, "max_tokens": 900}},
    "label": {"out": ROOT / "data/train/raw/labels.jsonl", "model": "meta-llama/Llama-3.3-70B-Instruct",
              "sampling": {"temperature": 0.0, "max_tokens": 600}},
}
RAW = STAGES["gen"]["out"]
lock = threading.Lock()


def done_slots():
    if not RAW.exists():
        return set()
    recs = [json.loads(l) for l in open(RAW, encoding="utf-8") if l.strip()]
    return {r["slot"] for r in recs if "error" not in r}


def call(client, model, provider, slot_id, msgs, prompt_version, sampling, seed):
    t0 = time.time()
    rec = {"slot": slot_id, "model": model, "provider": provider, "prompt_version": prompt_version,
           "sampling": {**sampling, "seed": seed}, "requested_at": datetime.now(timezone.utc).isoformat()}
    for attempt in range(4):
        try:
            r = client.chat_completion(messages=msgs, model=model, seed=seed, **sampling)
            rec.update({"response_text": r.choices[0].message.content, "finish_reason": r.choices[0].finish_reason,
                        "response_model": getattr(r, "model", None), "response_id": getattr(r, "id", None),
                        "usage": dict(r.usage) if getattr(r, "usage", None) else None,
                        "latency_s": round(time.time() - t0, 2), "attempts": attempt + 1})
            return rec
        except Exception as e:  # rate limits / transient provider errors: back off and retry
            err = f"{type(e).__name__}: {e}"[:500]
            if any(code in err for code in ("401", "402", "403")):  # auth/billing: retrying cannot help
                break
            time.sleep(5 * 2 ** attempt)
    rec.update({"error": err, "attempts": attempt + 1})
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES), default="gen")
    ap.add_argument("--model")
    ap.add_argument("--input", help="label stage: generations file (default data/train/raw/generations.jsonl)")
    ap.add_argument("--provider", default="auto")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--slots", help="comma-separated slot ids (pilot comparisons)")
    ap.add_argument("--out", help="raw output file (default data/train/raw/generations.jsonl)")
    args = ap.parse_args()
    global RAW
    cfg = STAGES[args.stage]
    RAW = Path(args.out).resolve() if args.out else cfg["out"]
    model, sampling = args.model or cfg["model"], cfg["sampling"]
    plan = json.load(open(ROOT / "data/train/train_plan.json"))["slots"]
    if args.slots:
        plan = [s for s in plan if s["slot"] in args.slots.split(",")]
    if args.stage == "label":  # import here: validate_train pulls in the embedding stack
        from validate_train import parse
        gens = {}
        for line in open(args.input or STAGES["gen"]["out"], encoding="utf-8"):
            r = json.loads(line)
            if "error" not in r:
                gens[r["slot"]] = r
        items = []
        for s in plan:
            try:
                d = parse(gens[s["slot"]]["response_text"])
                items.append((s["slot"], train_prompt.label_messages(d["leeftijd_kind"], d["bericht"])))
            except Exception:  # missing or unparseable generation: rejected later by validate_train
                continue
        version = train_prompt.LABEL_PROMPT_VERSION
    else:
        items = [(s["slot"], train_prompt.messages(s)) for s in plan]
        version = train_prompt.PROMPT_VERSION
    todo = [it for it in items if it[0] not in done_slots()][: args.limit]
    RAW.parent.mkdir(parents=True, exist_ok=True)
    # Record the hub snapshot of the model at run time. Providers do not report which snapshot/quantization they
    # serve, so this is the hub revision only, not proof of the served weights.
    run = {"run_started_at": datetime.now(timezone.utc).isoformat(), "stage": args.stage, "model": model,
           "provider": args.provider, "hub_model_sha_at_run": HfApi().model_info(model).sha,
           "prompt_version": version, "sampling": sampling, "n_requested": len(todo)}
    run["output"] = str(RAW.relative_to(ROOT))
    with open(ROOT / "data/train/raw/runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(run, ensure_ascii=False) + "\n")
    client = InferenceClient(provider=args.provider, timeout=120)
    n_ok = n_err = 0
    with ThreadPoolExecutor(args.workers) as ex, open(RAW, "a", encoding="utf-8") as out:
        futs = [ex.submit(call, client, model, args.provider, sid, msgs, version, sampling, 42 + int(sid.split("-")[1]))
                for sid, msgs in todo]
        for fut in as_completed(futs):
            rec = fut.result()
            with lock:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
            n_ok += "error" not in rec
            n_err += "error" in rec
            if (n_ok + n_err) % 25 == 0 or "error" in rec:
                print(f"{n_ok + n_err}/{len(todo)} ok={n_ok} err={n_err}", rec.get("error", ""), flush=True)
    print(f"done: ok={n_ok} err={n_err}")


if __name__ == "__main__":
    main()
