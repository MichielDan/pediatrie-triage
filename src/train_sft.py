"""SFT-LoRA on the silver training vignettes (prompt -> target JSON; loss on the completion only).

Usage: python src/train_sft.py --seed 1 [--model Qwen/Qwen3.5-0.8B] [--out runs/sft/seed1]
Needs data/train/sft_split.json (src/make_dev_split.py). Writes the LoRA adapter, stack.json and train_info.json.
Eval loss on silver-val is logged per epoch; the final adapter is kept (no checkpoint selection on test data).
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_log import LiveLog  # noqa: E402
from modeling import ROOT, amp_flags, load_base, load_tokenizer, write_stack  # noqa: E402
from triage_task import PROMPT_VERSION, load_train_split, render_prompt, target_json  # noqa: E402

# Full-attention layers + MLP (Qwen3, Qwen3.5) and Qwen3.5's linear-attention (Gated DeltaNet) projections.
# PEFT matches by name suffix, so names a model doesn't have are simply not used.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                "in_proj_qkv", "in_proj_z", "out_proj"]


def grad_ckpt(mode):
    return torch.cuda.is_available() if mode == "auto" else mode == "on"


def to_dataset(cases, tok):
    return Dataset.from_list([{"prompt": render_prompt(tok, c["leeftijd"], c["bericht"]), "completion": target_json(c)}
                              for c in cases])


def check_lengths(cases, tok, max_length):
    """Stop before loading the model if --max-length would cut answers off (truncation keeps the prompt and drops
    the completion; fully cut examples are silently dropped, which once left an empty training set)."""
    longest = max(len(tok(render_prompt(tok, c["leeftijd"], c["bericht"]) + target_json(c))["input_ids"]) + 1 for c in cases)  # +1: EOS
    if longest > max_length:
        sys.exit(f"--max-length {max_length} is too short: the longest example (prompt + answer) is {longest} tokens. "
                 f"Use at least {longest}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--out")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=1536)
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke tests only")
    ap.add_argument("--grad-checkpointing", choices=["auto", "on", "off"], default="auto",
                    help="auto = on with CUDA only; on saves memory on the Mac (MPS)")
    ap.add_argument("--logging-steps", type=int, default=10)
    args = ap.parse_args()
    out = Path(args.out or ROOT / f"runs/sft/seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(args.model)
    train, val = load_train_split("train"), load_train_split("silver_val")
    check_lengths(train + val, tok, args.max_length)
    cfg = SFTConfig(
        output_dir=str(out), seed=args.seed, num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=0.05,
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum, max_length=args.max_length, completion_only_loss=True,
        eos_token=tok.eos_token, **amp_flags(),
        gradient_checkpointing=grad_ckpt(args.grad_checkpointing), eval_strategy="epoch", save_strategy="no",
        logging_steps=args.logging_steps, report_to="none",
    )
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, target_modules=LORA_TARGETS,
                      task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=load_base(args.model), args=cfg, train_dataset=to_dataset(train, tok),
                         eval_dataset=to_dataset(val, tok), processing_class=tok, peft_config=lora,
                         callbacks=[LiveLog(out / "live.jsonl", "sft", args.seed)])
    trainer.train()
    trainer.save_model(str(out))
    write_stack(out, args.model)
    json.dump({"stage": "sft", "base": args.model, "seed": args.seed, "prompt_version": PROMPT_VERSION,
               "n_train": len(train), "n_val": len(val), "args": vars(args),
               "log_history": trainer.state.log_history}, open(out / "train_info.json", "w"), indent=1)


if __name__ == "__main__":
    main()
