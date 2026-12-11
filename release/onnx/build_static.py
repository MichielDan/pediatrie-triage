"""Build the free static Space (in-browser demo with Transformers.js) and the ONNX model repo folder.

Usage: python build_static.py TRIAGE_PROMPT_PY GUIDE_JSON ONNX_REPO SPACE_REPO OUT_DIR
Writes OUT_DIR/space/{index.html,README.md} and OUT_DIR/model/{README.md} (the ONNX files are copied separately).
"""
import importlib.util
import json
import sys
from pathlib import Path

tp_path, guide_path, onnx_repo, space_repo, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5])
spec = importlib.util.spec_from_file_location("triage_prompt", tp_path)
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)
guide = json.loads(Path(guide_path).read_text(encoding="utf-8"))
ALARM = {a["code"]: a["naam"] for a in guide["alarmsymptomen"]}
LEVELS = {u["code"]: u["naam"] for u in guide["urgentieschaal"]}
ORIG = "Michiel1/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO"
DATA = "Michiel1/pediatrie-triage-nl"
CODE = "MichielDan/pediatrie-triage"

HTML = r"""<!DOCTYPE html>
<html lang="nl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pediatrische triage (NL) – onderzoeksdemo</title>
<style>
  :root { --ink:#1f2328; --muted:#59636e; --line:#d1d9e0; --bg:#f6f8fa; --accent:#0b57d0; --warn-bg:#fff8c5; --warn-line:#d4a72c; }
  * { box-sizing:border-box; }
  body { margin:0; font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; color:var(--ink); background:#fff; }
  main { max-width:960px; margin:0 auto; padding:24px 16px 48px; }
  h1 { font-size:1.5rem; margin:0 0 8px; }
  p { margin:0 0 12px; }
  .warn { background:var(--warn-bg); border:1px solid var(--warn-line); border-radius:8px; padding:12px 16px; margin:16px 0 24px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:24px; }
  @media (max-width:760px) { .grid { grid-template-columns:1fr; } }
  label { display:block; font-weight:600; margin:0 0 4px; }
  input, textarea { width:100%; font:inherit; padding:8px 12px; border:1px solid var(--line); border-radius:8px; }
  textarea { min-height:150px; resize:vertical; }
  .field { margin:0 0 16px; }
  button { font:inherit; border-radius:8px; padding:8px 16px; cursor:pointer; border:1px solid var(--line); background:#fff; }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); font-weight:600; }
  button:disabled { opacity:.55; cursor:not-allowed; }
  button:focus-visible, input:focus-visible, textarea:focus-visible { outline:3px solid #80a7f0; outline-offset:1px; }
  .examples { display:flex; flex-wrap:wrap; gap:8px; margin:0 0 16px; }
  .examples button { font-size:.9rem; padding:4px 12px; }
  .panel { background:var(--bg); border:1px solid var(--line); border-radius:8px; padding:16px; min-height:150px; }
  .level { font-size:1.25rem; font-weight:700; margin:0 0 8px; }
  .muted { color:var(--muted); font-size:.9rem; }
  progress { width:100%; height:8px; }
  pre { white-space:pre-wrap; word-break:break-word; font-size:.85rem; background:#fff; border:1px solid var(--line); border-radius:8px; padding:8px 12px; margin:8px 0 0; }
  footer { margin-top:32px; border-top:1px solid var(--line); padding-top:16px; }
  footer a { color:var(--accent); }
</style>
</head>
<body>
<main>
  <h1>Pediatrische triage (NL) – onderzoeksdemo</h1>
  <p>Typ het bericht van een ouder over een ziek kind. Het model geeft een urgentie (U1–U5), alarmsymptomen en een korte motivering.
     Het model draait volledig in je browser: niets wat je typt verlaat je computer.</p>
  <div class="warn" role="note"><strong>Onderzoeksdemo, geen medisch hulpmiddel.</strong> Gebruik dit nooit om te beslissen of een kind zorg nodig heeft.
     Twijfel je? Bel je huisarts of de wachtpost (1733). Bij levensgevaar: <strong>112</strong>.</div>
  <div class="grid">
    <section aria-labelledby="in-h">
      <h2 id="in-h" class="muted" style="font-size:1rem;margin:0 0 12px">Invoer</h2>
      <div class="field"><label for="age">Leeftijd kind</label><input id="age" placeholder="bv. 2 jaar, 9 maanden"></div>
      <div class="field"><label for="msg">Bericht van de ouder</label>
        <textarea id="msg" placeholder="Beschrijf wat er met het kind aan de hand is."></textarea></div>
      <p class="muted" style="margin-bottom:4px">Voorbeelden</p>
      <div class="examples" id="examples"></div>
      <button class="primary" id="go" disabled>Model laden…</button>
    </section>
    <section aria-labelledby="out-h" aria-live="polite">
      <h2 id="out-h" class="muted" style="font-size:1rem;margin:0 0 12px">Resultaat</h2>
      <div class="panel" id="out">
        <p id="status">Het model wordt geladen (ongeveer 0,5 GB, eenmalig; daarna in de cache van je browser).</p>
        <progress id="bar" max="100" value="0" aria-label="Voortgang laden"></progress>
      </div>
      <details style="margin-top:12px"><summary class="muted">Ruwe modeluitvoer (JSON)</summary><pre id="raw">–</pre></details>
    </section>
  </div>
  <footer class="muted">
    <p>Model: <a href="https://huggingface.co/__ORIG__">__ORIG__</a> (grpo_v2 seed 2), hier als 4-bit ONNX:
       <a href="https://huggingface.co/__ONNX__">__ONNX__</a> · Data: <a href="https://huggingface.co/datasets/__DATA__">__DATA__</a>
       · Code: <a href="https://github.com/__CODE__">github.com/__CODE__</a></p>
    <p>Draait met <a href="https://huggingface.co/docs/transformers.js">Transformers.js</a> op WebGPU: gebruik een recente Chrome of Edge op een computer.
       De 4-bit-versie kan af en toe anders antwoorden dan het originele model. Cursusproject Advanced NLP, KU Leuven (Michiel Daneels, Lars Lagauw). Built with Llama.</p>
  </footer>
</main>
<script type="module">
import { AutoTokenizer, AutoModelForCausalLM } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

const MODEL = "__ONNX__";
const SYSTEM = __SYSTEM__;
const TEMPLATE = __TEMPLATE__;
const LEVELS = __LEVELS__;
const ALARM = __ALARM__;
const EXAMPLES = [
  ["2 jaar", "Onze dochter heeft sinds vannacht 39,5 koorts en wil niet meer drinken. Ze is erg suf."],
  ["7 jaar", "Mijn zoon heeft sinds gisteren een loopneus en hoest een beetje. Hij speelt en eet normaal."],
  ["14 maanden", "hij is van de zetel gevallen op zijn hoofd, heeft even niet gehuild en nu moet hij al 3 keer overgeven"],
];
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

for (const [age, msg] of EXAMPLES) {
  const b = document.createElement("button");
  b.type = "button"; b.textContent = `${age}: ${msg.slice(0, 38)}…`;
  b.onclick = () => { $("age").value = age; $("msg").value = msg; };
  $("examples").appendChild(b);
}

function parse(text) {
  let s = text.replace(/<think>[\s\S]*?<\/think>/g, "").trim();
  s = s.replace(/^```(?:json)?\s*/, "").replace(/\s*```$/, "").trim();
  try { const o = JSON.parse(s); return o && LEVELS[o.urgentie] ? o : null; } catch { return null; }
}

let tokenizer, model, device;
const files = {};
async function load() {
  const adapter = "gpu" in navigator ? await navigator.gpu.requestAdapter().catch(() => null) : null;
  if (!adapter) {
    $("out").innerHTML = "<p><strong>Deze demo heeft WebGPU nodig.</strong> Open de pagina in een recente Chrome of Edge op een computer. " +
      "Je browser ondersteunt WebGPU niet (of het staat uit), en het model draait niet op de CPU-versie van de browser.</p>";
    $("go").textContent = "WebGPU nodig"; return;
  }
  device = "webgpu";
  const progress_callback = (p) => {
    if (p.status === "progress" && p.total) {
      files[p.file] = [p.loaded, p.total];
      const [l, t] = Object.values(files).reduce((a, [x, y]) => [a[0] + x, a[1] + y], [0, 0]);
      $("bar").value = Math.round((100 * l) / t);
    }
  };
  tokenizer = await AutoTokenizer.from_pretrained(MODEL);
  model = await AutoModelForCausalLM.from_pretrained(MODEL, { dtype: "q4f16", device, progress_callback });
  $("out").innerHTML = "<p>Klaar (WebGPU). Typ een bericht of kies een voorbeeld.</p>";
  $("go").disabled = false; $("go").textContent = "Triage";
}

async function triage() {
  const age = $("age").value.trim() || "onbekend", msg = $("msg").value.trim();
  if (!msg) { $("out").innerHTML = "<p>Typ eerst een bericht.</p>"; return; }
  $("go").disabled = true; $("go").textContent = "Bezig…";
  $("out").innerHTML = "<p>Het model denkt na… (meestal een paar seconden)</p>";
  try {
    const user = TEMPLATE.replace("<<LEEFTIJD>>", age).replace("<<BERICHT>>", msg);
    let prompt = tokenizer.apply_chat_template([{ role: "system", content: SYSTEM }, { role: "user", content: user }],
      { tokenize: false, add_generation_prompt: true, enable_thinking: false });
    if (!prompt.endsWith("</think>\n\n")) prompt = prompt.replace(/<think>\n$/, "") + "<think>\n\n</think>\n\n";
    const inputs = tokenizer(prompt, { add_special_tokens: false });
    const t0 = performance.now();
    const out = await model.generate({ ...inputs, max_new_tokens: 300, do_sample: false });
    const n = inputs.input_ids.dims[1];
    const raw = tokenizer.batch_decode(out.slice(null, [n, null]), { skip_special_tokens: true })[0];
    $("raw").textContent = raw;
    const r = parse(raw);
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    if (!r) { $("out").innerHTML = "<p>Het model gaf geen geldige uitvoer. Zie de ruwe uitvoer hieronder.</p>"; return; }
    const alarms = (r.alarmsymptomen || []).map((c) => `<li>${esc(c)}: ${esc(ALARM[c] || "")}</li>`).join("") || "<li>geen</li>";
    $("out").innerHTML = `<p class="level">${esc(r.urgentie)} – ${esc(LEVELS[r.urgentie])}</p>
      <p><strong>Alarmsymptomen</strong></p><ul>${alarms}</ul>
      <p><strong>Motivering:</strong> ${esc(r.motivering || "")}</p><p class="muted">${secs} s · ${device}</p>`;
  } catch (e) {
    $("out").innerHTML = `<p>Er ging iets mis: ${esc(e.message || e)}</p>`;
  } finally {
    $("go").disabled = false; $("go").textContent = "Triage";
  }
}

$("go").onclick = triage;
load().catch((e) => { $("out").innerHTML = `<p>Het model kon niet laden: ${esc(e.message || e)}</p>`; });
</script>
</body>
</html>
"""
html = (HTML.replace("__SYSTEM__", json.dumps(tp.SYSTEM, ensure_ascii=False))
        .replace("__TEMPLATE__", json.dumps(tp.TEMPLATE, ensure_ascii=False))
        .replace("__LEVELS__", json.dumps(LEVELS, ensure_ascii=False))
        .replace("__ALARM__", json.dumps(ALARM, ensure_ascii=False))
        .replace("__CODE__", CODE).replace("__ONNX__", onnx_repo).replace("__ORIG__", ORIG).replace("__DATA__", DATA))

SPACE_README = f"""---
title: Pediatrische triage NL (demo)
emoji: 🩺
colorFrom: blue
colorTo: red
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
- {onnx_repo}
- {ORIG}
datasets:
- {DATA}
---

Research demo of [{ORIG}](https://huggingface.co/{ORIG}): type a parent's message about a sick child (Dutch/Flemish) and
get an urgency (U1–U5), alarm symptoms and a short rationale. **Not a medical device.**

The model runs entirely in your browser with [Transformers.js](https://huggingface.co/docs/transformers.js) on WebGPU:
open it in a recent Chrome or Edge on a computer. Without WebGPU the page says so (the browser's CPU backend lacks an
operator the model needs). It uses a 4-bit ONNX version of the model,
[{onnx_repo}](https://huggingface.co/{onnx_repo}), which can occasionally answer differently from the original.

Code, data pipeline, training, evaluation and the full write-up: https://github.com/{CODE}
(the README lists every release and the measured run times).

Why a static Space: Gradio Spaces on the free CPU now need a paid PRO subscription; static Spaces are free, and running
the model in the browser keeps it free for everyone. Course project Advanced NLP (KU Leuven), Michiel Daneels and
Lars Lagauw. Built with Llama.
"""

MODEL_README = f"""---
license: apache-2.0
language:
- nl
library_name: transformers.js
base_model: {ORIG}
pipeline_tag: text-generation
tags:
- medical
- triage
- pediatrics
- dutch
- flemish
- onnx
- built-with-llama
datasets:
- {DATA}
---

# {onnx_repo.split('/')[1]}

4-bit ONNX version of [{ORIG}](https://huggingface.co/{ORIG}) for in-browser use with Transformers.js. It powers the demo
Space [{space_repo}](https://huggingface.co/spaces/{space_repo}). Code: https://github.com/{CODE}.

> **Research model. NOT a medical device.** Do not use it to decide whether a child needs care. In an emergency, call 112.

## How it was made
- Graph: [onnx-community/Qwen3.5-0.8B-Text-ONNX](https://huggingface.co/onnx-community/Qwen3.5-0.8B-Text-ONNX), the same
  architecture (`Qwen3_5ForCausalLM`, tied embeddings).
- Weights: the 150 projections that LoRA changed during SFT + GRPO (`in_proj_qkv`, `in_proj_z`, `out_proj`, `q/k/v/o_proj`,
  `gate/up/down_proj`) were taken from the merged bf16 model and re-quantized with onnxruntime's 4-bit block quantizer
  (asymmetric, block 32), the same format as the base graph. Embeddings, norms and other weights were not trained and stay
  as they are.
- Checks: re-quantizing an untouched weight reproduces the base graph (99.8% identical bytes, identical scales); on 5 dev
  cases the q4 model on CPU gave the same urgency as the evaluation run in 4 of 5; the q4f16 model in the demo Space
  (WebGPU) answered the two example messages as expected (U2 and U5).
- Files: `onnx/model_q4f16.onnx` (WebGPU in the browser) and `onnx/model_q4.onnx` (fp32 activations; runs in Python
  onnxruntime on CPU, which is how it was tested; onnxruntime-web's WASM backend lacks `GatherBlockQuantized`, so in the
  browser use WebGPU).

## Usage (Transformers.js)
```js
import {{ AutoTokenizer, AutoModelForCausalLM }} from "@huggingface/transformers";
const tokenizer = await AutoTokenizer.from_pretrained("{onnx_repo}");
const model = await AutoModelForCausalLM.from_pretrained("{onnx_repo}", {{ dtype: "q4f16", device: "webgpu" }});
```
Always use the prompt from `triage_prompt.py` in [{ORIG}](https://huggingface.co/{ORIG}), with thinking disabled.

## License
Apache-2.0, like the original model. Built with Llama: the training labels come from Llama-3.3-70B-Instruct; see
`LLAMA_3.3_NOTICE.txt`.
"""

(out / "space").mkdir(parents=True, exist_ok=True)
(out / "model").mkdir(parents=True, exist_ok=True)
(out / "space" / "index.html").write_text(html, encoding="utf-8")
(out / "space" / "README.md").write_text(SPACE_README, encoding="utf-8")
(out / "model" / "README.md").write_text(MODEL_README, encoding="utf-8")
print("written", out / "space", out / "model")
