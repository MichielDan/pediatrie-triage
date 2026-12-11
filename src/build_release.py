"""Build the Hugging Face release (model, dataset, demo Space) in release/build/ (git-ignored).

Usage:
  python src/build_release.py dataset [--with-test]   # -> release/build/dataset/
  python src/build_release.py model [--check 5]       # -> release/build/model/ (merged weights + adapters)
  python src/build_release.py space                   # -> release/build/space/
  python src/build_release.py notebook                # -> release/build/notebook/ (Colab/Kaggle demo)
Cards and the demo app are in release/ (model_card.md, dataset_card.md, space_app.py, ...); this script copies them.
Released system: grpo_v2 seed 2 (GRPO on top of SFT seed 2), chosen on dev cost (lowest of the 3 seeds), never on
test. SFT seed 2 (its start model) is shipped as an adapter for comparison.
--with-test adds the 200 test cases with pediatrician-1 gold (released in v1.1 with pediatrician 1's consent, anonymous;
pediatrician 2's labels are never included). The dataset repo is gated so the test set stays out of web crawls.
--check n: run the merged model on n dev cases and compare with results/dev/grpo_v2_s2.predictions.jsonl.
Upload: hf upload <repo> release/build/<part> . --repo-type {model,dataset,space}
A Gradio Space on free CPU now needs HF PRO, so the demo is also shipped as a notebook that runs the same app code
(release/space_app.py) in Colab or Kaggle with a temporary share link.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from triage_task import LEVELS, ROOT, SYSTEM, parse_output, user_prompt  # noqa: E402

OUT = ROOT / "release/build"
CARDS = ROOT / "release"
BASE = "Qwen/Qwen3.5-0.8B"
SFT, GRPO = "runs/sft/seed2", "runs/grpo_v2/seed2"
VERSION = "1.0"


def codes(x):
    return sorted(x) if isinstance(x, list) else None  # free text / not filled -> unknown


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path.relative_to(ROOT)}: {len(rows)}")


def train_rows():
    split = json.load(open(ROOT / "data/train/sft_split.json"))
    val = set(split["val_ids"])
    rows = {"train": [], "validation": []}
    for r in map(json.loads, open(ROOT / "data/train/train_final.jsonl")):
        rows["validation" if r["train_id"] in val else "train"].append({
            "id": r["train_id"], "leeftijd_kind": r["leeftijd_kind"], "bericht": r["bericht"],
            "urgentie": r["urgentie"], "alarmsymptomen_aanwezig": r["alarmsymptomen_aanwezig"],
            "alarmsymptomen_afwezig": r["alarmsymptomen_afwezig"], "voldoende_informatie": r["voldoende_informatie"],
            "motivering": r["motivering"], "label_type": "silver (LLM)", "age_band": r["age_band"],
            "child_sex": r["child_sex"], "complaint_family": r["complaint_family"], "persona_uuid": r["persona_uuid"],
            "style_targets": r["style_targets"], "generator": r["generator"]["model"],
            "labeller": r["labeller"]["model"]})
    return rows


def eval_row(m, label, source, status):
    p = m["ai_proposal"]
    return {"id": m.get("dev_id") or m["test_id"], "leeftijd_kind": m["leeftijd_kind"],
            "leeftijd_maanden": m["leeftijd_maanden"], "bericht": m["beschrijving_ouder"],
            "urgentie": label.get("urgentie"), "alarmsymptomen_aanwezig": codes(label.get("alarmsymptomen_aanwezig")),
            "alarmsymptomen_afwezig": codes(label.get("alarmsymptomen_afwezig")),
            "voldoende_informatie": label.get("voldoende_informatie"), "gold_source": source, "review_status": status,
            "ai_voorstel_urgentie": p["voorstel_urgentie"],
            "ai_voorstel_alarmsymptomen": sorted(c["code"] for c in p["voorstel_alarmsymptomen_aanwezig"]),
            "intended_urgency": m["intended_urgency"], "age_band": m["age_band"],
            "complaint_family": m["complaint_family"], "caregiver_relation": m["caregiver_relation"],
            "persona_uuid": m["persona_uuid"], "style_targets": m["style_targets"]}


def dev_rows():
    reviewed = json.load(open(ROOT / "data/reviewed/dev_reviewed.json"))
    return [eval_row(m, reviewed[m["dev_id"]]["reviewed_label"] or {}, "pediater (AI-ondersteunde review)",
                     reviewed[m["dev_id"]]["review_status"])
            for m in json.load(open(ROOT / "data/dev_metadata.json"))["cases"]]


def test_rows():
    reviewed = json.load(open(ROOT / "data/reviewed/test_reviewed.json"))
    out = []
    for m in json.load(open(ROOT / "data/test_metadata.json"))["cases"]:
        rec = reviewed[m["test_id"]]
        if m["is_blind_shared"]:  # pediatrician 1's independent label (pediatrician 2 rated only 25, not released)
            label = rec.get("adjudicated_label") or rec["independent"]["p1"]
            src = "adjudicatie pediater 1+2" if rec.get("adjudicated_label") else "pediater 1 (blind, onafhankelijk)"
            row = eval_row(m, label, src, "blind")
            row["ai_voorstel_urgentie"] = row["ai_voorstel_alarmsymptomen"] = None  # labelled without the proposal
            out.append(row)
        else:
            out.append(eval_row(m, rec.get("reviewed_label") or {}, "pediater 1 (AI-ondersteunde review)",
                                str(rec.get("review_status"))))
    return out


def dataset(with_test):
    d = OUT / "dataset"
    shutil.rmtree(d, ignore_errors=True)
    for split, rows in train_rows().items():
        jsonl(d / f"train/{split}.jsonl", rows)
    jsonl(d / "eval/dev.jsonl", dev_rows())
    if with_test:
        jsonl(d / "eval/test.jsonl", test_rows())
    card = (CARDS / "dataset_card.md").read_text()
    if not with_test:  # drop the test split from the YAML config and mark it as not yet released
        card = card.replace("      - split: test\n        path: eval/test.jsonl\n", "").replace(
            "| pediatrician 1: 150 AI-assisted reviews + 50 blind independent labels |",
            "| **not yet in this version**: added once both pediatricians agree to publication |")
    (d / "README.md").write_text(card)
    for src, dst in [("guidelines/handleiding_v0.1.md", "guidelines/handleiding_v0.1.md"),
                     ("guidelines/handleiding_v0.1.json", "guidelines/handleiding_v0.1.json"),
                     ("data/reviewed/cost_matrix.json", "cost_matrix.json"),
                     ("release/LLAMA_3.3_NOTICE.txt", "LLAMA_3.3_NOTICE.txt")]:
        (d / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / src, d / dst)


def prompt_module():
    """Self-contained prompt + parser for model users, rendered from triage_task.py so it is byte-identical."""
    template = user_prompt("<<LEEFTIJD>>", "<<BERICHT>>")
    return f'''"""Prompt and output parser used in training and evaluation (prompt version triage-model-v1)."""
import json
import re

LEVELS = {LEVELS!r}
SYSTEM = {SYSTEM!r}
TEMPLATE = {template!r}


def messages(leeftijd, bericht):
    user = TEMPLATE.replace("<<LEEFTIJD>>", leeftijd).replace("<<BERICHT>>", bericht)
    return [{{"role": "system", "content": SYSTEM}}, {{"role": "user", "content": user}}]


def parse(text):
    """The model's JSON as a dict, or None if it is not valid output."""
    s = re.sub(r"^```(?:json)?\\s*|\\s*```$", "", re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()).strip()
    try:
        obj = json.loads(s)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) and obj.get("urgentie") in LEVELS else None
'''


def model(check):
    import torch
    from modeling import load_tokenizer, merge_adapters
    from transformers import AutoModelForCausalLM
    d = OUT / "model"
    shutil.rmtree(d, ignore_errors=True)
    m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    m = merge_adapters(m, [SFT, GRPO]).to(torch.bfloat16)
    tok = load_tokenizer(BASE)
    m.save_pretrained(d)
    tok.save_pretrained(d)
    for name, run in [("sft_seed2", SFT), ("grpo_v2_seed2", GRPO)]:
        (d / "adapters" / name).mkdir(parents=True)
        for f in ["adapter_config.json", "adapter_model.safetensors", "train_info.json"]:
            shutil.copy(ROOT / run / f, d / "adapters" / name / f)
    (d / "triage_prompt.py").write_text(prompt_module())
    (d / "README.md").write_text((CARDS / "model_card.md").read_text())
    shutil.copy(CARDS / "LLAMA_3.3_NOTICE.txt", d / "LLAMA_3.3_NOTICE.txt")
    print(f"model written to {d.relative_to(ROOT)}")
    if check:
        check_model(d, check)


def check_model(d, n):
    """Load the release folder exactly as a user would and compare with the dev predictions of grpo_v2 seed 2."""
    import importlib.util
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    spec = importlib.util.spec_from_file_location("triage_prompt", d / "triage_prompt.py")
    tp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tp)
    from triage_task import load_dev, render_prompt
    tok, m = AutoTokenizer.from_pretrained(d), AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32)
    ref = {r["id"]: r for r in map(json.loads, open(ROOT / "results/dev/grpo_v2_s2.predictions.jsonl"))}
    same = 0
    for case in load_dev()[0][:n]:
        prompt = tok.apply_chat_template(tp.messages(case["leeftijd"], case["bericht"]), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        assert prompt == render_prompt(tok, case["leeftijd"], case["bericht"]), "prompt differs from training"
        enc = tok(prompt, return_tensors="pt")
        out = m.generate(**enc, max_new_tokens=300, do_sample=False)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        got, want = (parse_output(text) or {}).get("urgentie"), ref[case["id"]]["pred"]
        same += got == want
        print(f"{case['id']}: release {got}, eval {want}")
    shutil.rmtree(d / "__pycache__", ignore_errors=True)
    print(f"{same}/{n} urgencies equal to the evaluation run (small differences can come from bf16 vs fp16 on T4)")


def space():
    d = OUT / "space"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    shutil.copy(CARDS / "space_app.py", d / "app.py")
    shutil.copy(CARDS / "space_README.md", d / "README.md")
    shutil.copy(CARDS / "space_requirements.txt", d / "requirements.txt")
    shutil.copy(ROOT / "guidelines/handleiding_v0.1.json", d / "handleiding_v0.1.json")
    print(f"space written to {d.relative_to(ROOT)}")


def notebook():
    """The Space app as a notebook: guide labels inlined (the dataset is gated), GPU if available, share link."""
    guide = json.load(open(ROOT / "guidelines/handleiding_v0.1.json"))
    codes = {"alarmsymptomen": [{"code": a["code"], "naam": a["naam"]} for a in guide["alarmsymptomen"]],
             "urgentieschaal": [{"code": u["code"], "naam": u["naam"]} for u in guide["urgentieschaal"]]}
    app = (CARDS / "space_app.py").read_text()
    for old, new in [('CODES = json.load(open("handleiding_v0.1.json"))  # bundled: the dataset repo is gated',
                      "CODES = " + json.dumps(codes, ensure_ascii=False, indent=1)),
                     ("from_pretrained(REPO, dtype=torch.float32).eval()",
                      "from_pretrained(REPO, dtype=DTYPE).to(DEV).eval()"),
                     ('enc = tok(prompt, return_tensors="pt")', 'enc = tok(prompt, return_tensors="pt").to(DEV)'),
                     ("demo.launch()", "demo.launch(share=True, debug=True)")]:
        assert old in app, old
        app = app.replace(old, new)
    app = app.replace("REPO = ", 'DEV = "cuda" if torch.cuda.is_available() else "cpu"\n'
                      "DTYPE = torch.float16 if DEV == \"cuda\" else torch.float32\nREPO = ", 1)
    intro = ("# Pediatrische triage (NL): demo\n\n"
             "Interactive demo of [Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO](https://huggingface.co/Michiel1/"
             "Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO). **Research demo, not a medical device.** Built with Llama.\n\n"
             "1. Colab: *Runtime > Change runtime type > T4 GPU* (CPU also works, about 2–3 minutes per answer). "
             "Kaggle: turn on *Internet* and optionally a GPU.\n"
             "2. *Run all*. The last cell prints a public `gradio.live` link (valid 72 hours) and shows the app inline.")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro},
             {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
              "source": "!pip install -q transformers==5.25.0 gradio"},
             {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": app}]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                       "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
    d = OUT / "notebook"
    d.mkdir(parents=True, exist_ok=True)
    (d / "demo_pediatrie_triage.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print(f"notebook written to {d.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["dataset", "model", "space", "notebook"])
    ap.add_argument("--with-test", action="store_true")
    ap.add_argument("--check", type=int, default=0)
    args = ap.parse_args()
    if args.part == "dataset":
        dataset(args.with_test)
    elif args.part == "model":
        model(args.check)
    elif args.part == "space":
        space()
    else:
        notebook()


if __name__ == "__main__":
    main()
