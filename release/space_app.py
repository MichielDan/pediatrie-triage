"""Demo of Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO: a parent's message about a sick child -> urgency U1-U5 + alarm codes.
Research demo only, not a medical device."""
import importlib.util
import json
from pathlib import Path

import gradio as gr
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "Michiel1/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO"
spec = importlib.util.spec_from_file_location("triage_prompt", hf_hub_download(REPO, "triage_prompt.py"))
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)
tok = AutoTokenizer.from_pretrained(REPO)
model = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32).eval()

# The guide ships with the Space (build_release.py copies it): the dataset repo is gated, so an anonymous download fails.
CODES = json.load(open(Path(__file__).with_name("handleiding_v0.1.json"), encoding="utf-8"))
ALARM = {a["code"]: a["naam"] for a in CODES["alarmsymptomen"]}
LEVELS = {u["code"]: f'{u["code"]} – {u["naam"]}' for u in CODES["urgentieschaal"]}
WARNING = ("**Onderzoeksdemo, geen medisch hulpmiddel.** Gebruik dit nooit om te beslissen of een kind zorg nodig "
           "heeft. Twijfel je? Bel je huisarts of de wachtpost (1733). Bij levensgevaar: **112**.")


@torch.inference_mode()
def triage(leeftijd, bericht):
    if not bericht.strip():
        return "Typ eerst een bericht.", ""
    prompt = tok.apply_chat_template(tp.messages(leeftijd.strip() or "onbekend", bericht.strip()), tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    enc = tok(prompt, return_tensors="pt")
    out = model.generate(**enc, max_new_tokens=300, do_sample=False)
    raw = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    res = tp.parse(raw)
    if res is None:
        return "Het model gaf geen geldige uitvoer.", raw
    alarms = "\n".join(f"- {c}: {ALARM.get(c, '')}" for c in res.get("alarmsymptomen", [])) or "- geen"
    return (f"### {LEVELS[res['urgentie']]}\n\n**Alarmsymptomen**\n{alarms}\n\n**Motivering:** "
            f"{res.get('motivering', '')}"), raw


with gr.Blocks(title="Pediatrische triage (NL) – demo") as demo:
    gr.Markdown("# Pediatrische triage (NL) – onderzoeksdemo\n" + WARNING)
    with gr.Row():
        with gr.Column():
            leeftijd = gr.Textbox(label="Leeftijd kind", placeholder="bv. 2 jaar, 9 maanden")
            bericht = gr.Textbox(label="Bericht van de ouder", lines=5,
                                 placeholder="Beschrijf wat er met het kind aan de hand is.")
            knop = gr.Button("Triage", variant="primary")
            gr.Examples([["2 jaar", "Onze dochter heeft sinds vannacht 39,5 koorts en wil niet meer drinken. Ze is erg suf."],
                         ["7 jaar", "Mijn zoon heeft sinds gisteren een loopneus en hoest een beetje. Hij speelt en eet normaal."]],
                        [leeftijd, bericht])
        with gr.Column():
            uitkomst = gr.Markdown()
            ruw = gr.Textbox(label="Ruwe modeluitvoer (JSON)", lines=4)
    knop.click(triage, [leeftijd, bericht], [uitkomst, ruw])
    gr.Markdown("Model: [Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO](https://huggingface.co/" + REPO + ") · "
                "Data: [pediatrie-triage-nl](https://huggingface.co/datasets/Michiel1/pediatrie-triage-nl) · Built with Llama")

demo.launch()
