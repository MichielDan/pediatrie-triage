"""Model loading shared by training and evaluation.

Every training run writes `stack.json` next to its LoRA adapter:
  {"base": "<HF id>", "merge_first": ["runs/sft/seed1"], "adapter": "runs/grpo/seed1"}
GRPO starts from base+SFT merged, so loading a GRPO run = base -> merge SFT adapter -> apply GRPO adapter.
Paths are stored relative to the project root so runs move between machines unchanged.
"""
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def rel(path):
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def dtype():
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16 if torch.cuda.is_available() else torch.float32


def load_tokenizer(base):
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base(base, load_4bit=False):
    kw = {"dtype": dtype()}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=dtype(), bnb_4bit_use_double_quant=True)
        kw["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(base, **kw)
    if not load_4bit and torch.cuda.is_available():
        model = model.to("cuda")
    return model


def merge_adapters(model, adapter_dirs):
    from peft import PeftModel
    for d in adapter_dirs:
        model = PeftModel.from_pretrained(model, str(ROOT / d)).merge_and_unload()
    return model


def write_stack(out_dir, base, merge_first=()):
    stack = {"base": base, "merge_first": [rel(d) for d in merge_first], "adapter": rel(out_dir)}
    json.dump(stack, open(Path(out_dir) / "stack.json", "w"), indent=1)


def read_stack(run_dir):
    return json.load(open(Path(run_dir) / "stack.json"))


def load_for_inference(model_or_run, load_4bit=False):
    """model_or_run: an HF model id (zero-shot) or a run directory containing stack.json. Returns (model, tok, base)."""
    if (Path(model_or_run) / "stack.json").exists():
        s = read_stack(model_or_run)
        model = merge_adapters(load_base(s["base"]), s["merge_first"] + [s["adapter"]])
        base = s["base"]
    else:
        base = model_or_run
        model = load_base(base, load_4bit)
    model.eval()
    return model, load_tokenizer(base), base
