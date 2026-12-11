"""Greedy-generate with the converted ONNX model on N dev cases and compare the urgency with the evaluation run of
grpo_v2 seed 2 (results/dev/grpo_v2_s2.predictions.jsonl). CPU, onnxruntime.

Usage: python test_onnx.py ONNX_FILE TOKENIZER_DIR TRIAGE_PROMPT_PY REPO_DIR N
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import jinja2
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

onnx_file, tok_dir, tp_path, repo, n = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), int(sys.argv[5])
spec = importlib.util.spec_from_file_location("triage_prompt", tp_path)
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
env = jinja2.Environment()
env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
template = env.from_string((tok_dir / "chat_template.jinja").read_text())
eos = set(json.loads((tok_dir / "generation_config.json").read_text())["eos_token_id"] if isinstance(
    json.loads((tok_dir / "generation_config.json").read_text())["eos_token_id"], list) else
    [json.loads((tok_dir / "generation_config.json").read_text())["eos_token_id"]])
eos.add(tok.token_to_id("<|im_end|>"))

sess = ort.InferenceSession(onnx_file, providers=["CPUExecutionProvider"])
inputs = {i.name: i for i in sess.get_inputs()}
out_names = [o.name for o in sess.get_outputs()]
NP = {"tensor(float16)": np.float16, "tensor(float)": np.float32}


def past_name(present):
    return present.replace("present_conv", "past_conv").replace("present_recurrent", "past_recurrent").replace(
        "present.", "past_key_values.")


def generate(prompt, max_new=300):
    ids = tok.encode(prompt, add_special_tokens=False).ids
    feeds = {}
    for name, i in inputs.items():
        if name.startswith(("past_conv", "past_recurrent", "past_key_values")):
            shape = [1 if d == "batch_size" else 0 if isinstance(d, str) else d for d in i.shape]
            feeds[name] = np.zeros(shape, dtype=NP[i.type])
    out, cur, total = [], ids, len(ids)
    for _ in range(max_new):
        feeds["input_ids"] = np.array([cur], dtype=np.int64)
        feeds["attention_mask"] = np.ones((1, total), dtype=np.int64)
        feeds["num_logits_to_keep"] = np.array(1, dtype=np.int64)
        res = dict(zip(out_names, sess.run(None, feeds)))
        nxt = int(np.argmax(res["logits"][0, -1]))
        if nxt in eos:
            break
        out.append(nxt)
        for k, v in res.items():
            if k != "logits":
                feeds[past_name(k)] = v
        cur, total = [nxt], total + 1
    return tok.decode(out, skip_special_tokens=True)


cases = {c["dev_id"]: c for c in json.loads((repo / "data/dev_metadata.json").read_text())["cases"]}
preds = [json.loads(l) for l in open(repo / "results/dev/grpo_v2_s2.predictions.jsonl")][:n]
same = 0
for p in preds:
    c = cases[p["id"]]
    prompt = template.render(messages=tp.messages(c["leeftijd_kind"], c["beschrijving_ouder"]),
                             add_generation_prompt=True, enable_thinking=False)
    t = time.time()
    raw = generate(prompt)
    res = tp.parse(raw)
    got = res["urgentie"] if res else None
    same += got == p["pred"]
    print(json.dumps({"id": p["id"], "onnx": got, "eval_run": p["pred"], "gold": p["gold"],
                      "onnx_alarm": res.get("alarmsymptomen") if res else None, "eval_alarm": p["pred_alarm"],
                      "secs": round(time.time() - t, 1), "raw": raw[:160]}, ensure_ascii=False), flush=True)
print(f"SUMMARY {same}/{len(preds)} urgencies equal to the evaluation run", flush=True)
