# In-browser demo: ONNX conversion and static Space

The demo Space [larslagauw110100/pediatrie-triage-demo](https://huggingface.co/spaces/larslagauw110100/pediatrie-triage-demo)
is a free static Space: the model runs in the visitor's browser with Transformers.js on WebGPU (recent Chrome or Edge on
a computer). onnxruntime-web's CPU (WASM) backend lacks `GatherBlockQuantized`, so there is no CPU fallback in the browser;
the page says so when WebGPU is missing. Gradio Spaces on the free CPU need a paid PRO subscription; the Gradio app in
`release/space_app.py` is written for a PRO Space but was not run.

The model it loads is [larslagauw110100/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO-ONNX](https://huggingface.co/larslagauw110100/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO-ONNX),
a 4-bit ONNX version of the released model (grpo_v2 seed 2).

## How it was made (about 10 s on a laptop CPU)
- `swap_weights.py`: takes the 4-bit graph of `onnx-community/Qwen3.5-0.8B-Text-ONNX` (same architecture) and replaces the
  150 projections that LoRA trained with our merged weights, re-quantized with onnxruntime's 4-bit block quantizer
  (asymmetric, block 32, as in the base graph). Checks: re-quantizing an untouched weight reproduces the base graph
  (99.8% identical bytes, identical scales), and every replaced weight correlates > 0.98 with the base weight.
- `test_onnx.py`: greedy generation with onnxruntime on dev cases, compared with `results/dev/grpo_v2_s2.predictions.jsonl`.
  Result for q4 on CPU: 4 of 5 urgencies equal to the evaluation run (differences come from the 4-bit quantization).
  The q4f16 model in the Space (WebGPU, Chrome) answered the three example messages with U2, U5 and U2 in 1–2 s each.
- `build_static.py`: writes the Space (`index.html`, `README.md`, with the exact training prompt from
  `triage_prompt.py` and the alarm-code names from the guide) and the ONNX model card.
- `guarded.py`: runs a command under the memory guard of `src/guard.py` (macOS), as for every model run on the Mac.

## Reproduce
```bash
pip install onnx onnx_ir onnxruntime numpy tokenizers jinja2 huggingface_hub
hf download onnx-community/Qwen3.5-0.8B-Text-ONNX --include "onnx/model_q4*" "*.json" chat_template.jinja --local-dir base-text-onnx
hf download Michiel1/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO model.safetensors triage_prompt.py --local-dir ours
python swap_weights.py base-text-onnx ours/model.safetensors q4 out      # and q4f16
python test_onnx.py out/onnx/model_q4.onnx base-text-onnx ours/triage_prompt.py ../.. 5
python build_static.py ours/triage_prompt.py ../../guidelines/handleiding_v0.1.json \
  larslagauw110100/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO-ONNX larslagauw110100/pediatrie-triage-demo site
```
The model repo also gets `config.json`, `generation_config.json`, the tokenizer files and `chat_template.jinja` from the
base ONNX repo (identical tokenization to ours), plus `LLAMA_3.3_NOTICE.txt`.
