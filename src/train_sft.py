"""SFT-LoRA on the silver training vignettes (prompt -> target JSON; loss on the completion only).

Usage: python src/train_sft.py --seed 1 [--model Qwen/Qwen3-1.7B] [--out runs/sft/seed1]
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
from modeling import ROOT, dtype, load_tokenizer, write_stack  # noqa: E402
from triage_task import PROMPT_VERSION, load_train_split, render_prompt, target_json  # noqa: E402

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def to_dataset(cases, tok):
    return Dataset.from_list([{"prompt": render_prompt(tok, c["leeftijd"], c["bericht"]), "completion": target_json(c)}
                              for c in cases])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=1536)
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke tests only")
    args = ap.parse_args()
    out = Path(args.out or ROOT / f"runs/sft/seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(args.model)
    train, val = load_train_split("train"), load_train_split("silver_val")
    cfg = SFTConfig(
        output_dir=str(out), seed=args.seed, num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=0.05,
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum, max_length=args.max_length, completion_only_loss=True,
        eos_token=tok.eos_token, bf16=dtype() == torch.bfloat16, fp16=dtype() == torch.float16,
        gradient_checkpointing=torch.cuda.is_available(), eval_strategy="epoch", save_strategy="no",
        logging_steps=10, report_to="none", model_init_kwargs={"dtype": dtype()},
    )
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, target_modules=LORA_TARGETS,
                      task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=args.model, args=cfg, train_dataset=to_dataset(train, tok),
                         eval_dataset=to_dataset(val, tok), processing_class=tok, peft_config=lora)
    trainer.train()
    trainer.save_model(str(out))
    write_stack(out, args.model)
    json.dump({"stage": "sft", "base": args.model, "seed": args.seed, "prompt_version": PROMPT_VERSION,
               "n_train": len(train), "n_val": len(val), "args": vars(args),
               "log_history": trainer.state.log_history}, open(out / "train_info.json", "w"), indent=1)


if __name__ == "__main__":
    main()
