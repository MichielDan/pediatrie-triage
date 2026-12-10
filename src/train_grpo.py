"""GRPO from the SFT model with the asymmetric triage reward (src/reward.py).

Usage: python src/train_grpo.py --seed 1 --sft runs/sft/seed1 [--costs cost_matrix.json] [--out runs/grpo/seed1]
The SFT adapter is merged into the base first and GRPO trains a fresh LoRA on top, so with --beta > 0 the KL
reference is the SFT model (adapter disabled), not the raw base model.
"""
import argparse
import json
import sys
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_log import LiveLog  # noqa: E402
from modeling import ROOT, amp_flags, load_base, load_tokenizer, merge_adapters, read_stack, write_stack  # noqa: E402
from reward import cost_source, load_costs, trl_reward_funcs  # noqa: E402
from train_sft import LORA_TARGETS, grad_ckpt  # noqa: E402
from triage_task import PROMPT_VERSION, load_train_split, render_prompt  # noqa: E402


def to_dataset(cases, tok):
    return Dataset.from_list([{"prompt": render_prompt(tok, c["leeftijd"], c["bericht"]), "urgentie": c["urgentie"],
                               "alarm": c["alarm"]} for c in cases])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--sft", required=True, help="SFT run directory (with stack.json)")
    ap.add_argument("--out")
    ap.add_argument("--costs", help="JSON 5x5 cost matrix; default = approved matrix, else proposal (reward.py)")
    ap.add_argument("--reward-weights", type=float, nargs=3, default=[1.0, 0.25, 0.25], metavar=("COST", "ALARM", "FORMAT"))
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.0, help="KL coefficient towards the SFT model")
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16, help="completions per device per step (multiple of num-generations)")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--generation-batch", type=int, default=0,
                    help="answers generated at once (multiple of --batch and --num-generations); 0 = batch x grad-accum")
    ap.add_argument("--scale-rewards", choices=["group", "batch", "none"], default="group",
                    help="advantage scaling: group = divide by each prompt group's reward sd (TRL default, main run); "
                         "batch = by the whole batch's sd, so groups that differ only in the small alarm reward get "
                         "small advantages; none = no scaling (Dr. GRPO)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-completion-length", type=int, default=256)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--vllm", action="store_true", help="generate with vLLM (colocate mode) if installed")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke tests only")
    ap.add_argument("--grad-checkpointing", choices=["auto", "on", "off"], default="auto",
                    help="auto = on with CUDA only; on saves memory on the Mac (MPS)")
    ap.add_argument("--logging-steps", type=int, default=5)
    args = ap.parse_args()
    out = Path(args.out or ROOT / f"runs/grpo/seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)

    stack = read_stack(args.sft)
    base = stack["base"]
    sft_chain = stack["merge_first"] + [stack["adapter"]]
    tok = load_tokenizer(base)
    tok.padding_side = "left"
    model = merge_adapters(load_base(base), sft_chain)
    costs = load_costs(args.costs)
    print(f"cost matrix: {cost_source(args.costs)}", flush=True)
    train = load_train_split("train")

    cfg = GRPOConfig(
        output_dir=str(out), seed=args.seed, num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=0.03, beta=args.beta,
        scale_rewards=args.scale_rewards,
        num_generations=args.num_generations, per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum, temperature=args.temperature,
        **({"generation_batch_size": args.generation_batch} if args.generation_batch else {}),
        max_completion_length=args.max_completion_length, reward_weights=args.reward_weights,
        **amp_flags(),
        gradient_checkpointing=grad_ckpt(args.grad_checkpointing), use_vllm=args.vllm,
        **({"vllm_mode": "colocate"} if args.vllm else {}),
        save_strategy="no", logging_steps=args.logging_steps, log_completions=True, report_to="none",
    )
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, target_modules=LORA_TARGETS,
                      task_type="CAUSAL_LM")
    trainer = GRPOTrainer(model=model, reward_funcs=trl_reward_funcs(costs), args=cfg,
                          train_dataset=to_dataset(train, tok), processing_class=tok, peft_config=lora,
                          callbacks=[LiveLog(out / "live.jsonl", "grpo", args.seed)])
    trainer.train()
    trainer.save_model(str(out))
    write_stack(out, base, merge_first=[ROOT / d for d in sft_chain])
    json.dump({"stage": "grpo", "base": base, "sft": sft_chain, "seed": args.seed, "prompt_version": PROMPT_VERSION,
               "costs": costs, "cost_source": cost_source(args.costs), "n_train": len(train), "args": vars(args),
               "log_history": trainer.state.log_history}, open(out / "train_info.json", "w"), indent=1)


if __name__ == "__main__":
    main()
