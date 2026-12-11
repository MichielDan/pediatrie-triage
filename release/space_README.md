---
title: Pediatrische triage NL (demo)
emoji: 🩺
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
models:
- Michiel1/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO
datasets:
- Michiel1/pediatrie-triage-nl
---

Research demo of [Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO](https://huggingface.co/Michiel1/Llama-pediatrie-triage-Qwen3.5-0.8B-GRPO): type a parent's message about a sick child (Dutch/Flemish) and get an urgency (U1–U5), alarm symptoms and a short rationale. **Not a medical device.** Runs on a free CPU, so an answer takes about 2–3 minutes. Built with Llama.
