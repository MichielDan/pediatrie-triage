"""Put the fine-tuned weights of Michiel1/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO into the 4-bit ONNX graph of
onnx-community/Qwen3.5-0.8B-Text-ONNX (same architecture: Qwen3_5ForCausalLM, tied embeddings).

Only the LoRA-trained projections differ from the base model (LoRA targets: in_proj_qkv, in_proj_z, out_proj, q/k/v/o,
gate/up/down; embeddings, norms, conv and in_proj_a/b are untouched), so only those MatMulNBits weights are
re-quantized, with onnxruntime's own 4-bit block quantizer (asymmetric, block 32, as in the base graph).

Checks before writing: (1) re-quantizing an UNTOUCHED weight from our safetensors must reproduce the base graph's
bytes (same quantizer, same layout); (2) each replaced weight, dequantized, must correlate > 0.98 with the base one
(LoRA is a small change: a low correlation would mean a wrong layout).

Usage: python swap_weights.py BASE_DIR OURS_SAFETENSORS VARIANT OUT_DIR    (VARIANT: q4f16 or q4)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime.capi._pybind_state import quantize_matmul_4bits

base_dir, ours_path, variant, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
TARGETS = {"in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
           "down_proj"}
HF_BLOCK = {"gdn": "linear_attn", "attn": "self_attn", "mlp": "mlp"}


def safetensors_reader(path):
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        hdr = json.loads(fh.read(n))
    base = 8 + n
    mm = np.memmap(path, dtype=np.uint8, mode="r")

    def get(name):
        h = hdr[name]
        s, e = h["data_offsets"]
        raw = np.asarray(mm[base + s:base + e])
        if h["dtype"] == "BF16":
            return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(h["shape"])
        return raw.view({"F32": np.float32, "F16": np.float16}[h["dtype"]]).astype(np.float32).reshape(h["shape"])
    return {k for k in hdr if k != "__metadata__"}, get


def quantize(w_out_in, block):
    """HF Linear weight [N, K] -> (packed [N, kb, block/2] uint8, scales [N, kb] f32, zp [N, ceil(kb/2)] uint8)."""
    fp = np.ascontiguousarray(w_out_in.T.astype(np.float32))  # MatMul B is [K, N]
    k, n = fp.shape
    kb = (k + block - 1) // block
    packed = np.zeros((n, kb, block // 2), dtype=np.uint8)
    scales = np.zeros((n, kb), dtype=np.float32)
    zp = np.zeros((n, (kb + 1) // 2), dtype=np.uint8)
    quantize_matmul_4bits(packed, fp, scales, zp, block, n, k, False)
    return packed, scales, zp


def dequantize(packed, scales, zp, n, k, block):
    kb = (k + block - 1) // block
    p = packed.reshape(n, kb, block // 2)
    q = np.stack([p & 0x0F, p >> 4], axis=-1).reshape(n, kb, block).astype(np.float32)
    z = zp.reshape(n, -1)
    z = np.stack([z & 0x0F, z >> 4], axis=-1).reshape(n, -1)[:, :kb].astype(np.float32)
    w = (q - z[:, :, None]) * scales.reshape(n, kb).astype(np.float32)[:, :, None]
    return w.reshape(n, kb * block)[:, :k]


model = onnx.load(base_dir / "onnx" / f"model_{variant}.onnx")  # with its external data
inits = {i.name: i for i in model.graph.initializer}
names, get = safetensors_reader(ours_path)
prefix = "model.language_model." if any(k.startswith("model.language_model.") for k in names) else "model."

checked_untouched, replaced, report = False, 0, []
for node in model.graph.node:
    if node.op_type != "MatMulNBits":
        continue
    m = re.match(r"/model/layers\.(\d+)/(gdn|attn|mlp)/(\w+)/MatMul_Quant$", node.name)
    if not m:
        report.append(f"skip {node.name} (not a layer projection)")
        continue
    layer, blk, proj = m.groups()
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    k, n, block = attrs["K"], attrs["N"], attrs["block_size"]
    assert attrs["bits"] == 4, attrs
    hf_name = f"{prefix}layers.{layer}.{HF_BLOCK[blk]}.{proj}.weight"
    assert hf_name in names, f"missing {hf_name}"
    w = get(hf_name)
    assert w.shape == (n, k), (hf_name, w.shape, (n, k))
    q_init, s_init, z_init = (inits[x] for x in node.input[1:4])
    base_q, base_s, base_z = (numpy_helper.to_array(x) for x in (q_init, s_init, z_init))
    packed, scales, zp = quantize(w, block)
    if proj not in TARGETS:
        if not checked_untouched:  # check (1)
            same = np.mean(packed.reshape(base_q.shape) == base_q)
            sdiff = np.max(np.abs(scales.reshape(base_s.shape).astype(np.float32) - base_s.astype(np.float32)))
            report.append(f"check untouched {hf_name}: packed bytes equal {same:.4f}, max scale diff {sdiff:.2e}")
            assert same > 0.98, "re-quantizing an untouched weight does not reproduce the base graph"
            checked_untouched = True
        continue
    base_w = dequantize(base_q, base_s, base_z, n, k, block)
    corr = np.corrcoef(base_w.ravel(), w.ravel())[0, 1]  # check (2)
    assert corr > 0.98, f"{hf_name}: correlation with base only {corr:.3f}: layout mismatch?"
    replaced += 1
    if replaced <= 3 or replaced % 40 == 0:
        report.append(f"replace {hf_name}: corr with base {corr:.4f}")
    for init, arr in ((q_init, packed), (s_init, scales.astype(base_s.dtype)), (z_init, zp)):
        init.CopyFrom(numpy_helper.from_array(arr.reshape(numpy_helper.to_array(init).shape), init.name))

assert checked_untouched, "no untouched weight to check the quantizer against"
print("\n".join(report), flush=True)
print(f"replaced {replaced} weights", flush=True)
out = out_dir / "onnx"
out.mkdir(parents=True, exist_ok=True)
onnx.save_model(model, out / f"model_{variant}.onnx", save_as_external_data=True, all_tensors_to_one_file=True,
                location=f"model_{variant}.onnx_data", size_threshold=1024)
print(f"written {out / f'model_{variant}.onnx'}", flush=True)
