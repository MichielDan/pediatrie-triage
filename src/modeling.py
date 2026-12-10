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


def cuda_bf16():
    """Native bf16 (Ampere or newer). Older GPUs such as Kaggle's T4/P100 only emulate bf16, which is slow."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def dtype():
    """Weight dtype: bf16 on Ampere+ CUDA and on the Mac GPU (halves memory); fp32 on older CUDA (T4/P100), where
    training then runs in fp16 mixed precision (amp_flags) instead of risking fp16 overflow in the weights; fp32 on CPU."""
    if torch.cuda.is_available():
        return torch.bfloat16 if cuda_bf16() else torch.float32
    return torch.bfloat16 if torch.backends.mps.is_available() else torch.float32


def amp_flags():
    """Trainer mixed-precision flags: CUDA only (bf16 on Ampere+, fp16 autocast on older GPUs).
    On MPS the weights are already bf16 and LoRA stays fp32 (peft)."""
    cuda = torch.cuda.is_available()
    return {"bf16": cuda and cuda_bf16(), "fp16": cuda and not cuda_bf16()}


def load_tokenizer(base):
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base(base, load_4bit=False):
    kw = {"dtype": dtype()}
    if load_4bit:  # inference only (the zero-shot reference): half precision is fine there
        half = torch.bfloat16 if cuda_bf16() else torch.float16
        kw["dtype"] = half
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=half, bnb_4bit_use_double_quant=True)
        kw["device_map"] = "auto"
    else:
        kw["device_map"] = {"": device()}  # load straight onto the GPU: no second full copy in CPU memory
    # For Qwen3.5 (a vision-language checkpoint) this loads only the text model (Qwen3_5ForCausalLM).
    return AutoModelForCausalLM.from_pretrained(base, **kw)


def device():
    """CUDA if present, else Apple-silicon GPU (MPS, bf16 weights), else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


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
