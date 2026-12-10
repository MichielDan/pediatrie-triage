"""Shared task definition for training and evaluation: model prompt, target format, output parser, data loading.

The SAME prompt is used for zero-shot, SFT and GRPO (only the training signal changes between systems).
Model output JSON: {"urgentie": "U1".."U5", "alarmsymptomen": [A-codes present], "motivering": "..."}.
Prompts are rendered to plain strings with the chat template (Qwen3: thinking disabled), so SFT, GRPO and
evaluation see byte-identical prompts.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guide  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ["U1", "U2", "U3", "U4", "U5"]
ALARM_CODES = [a[0] for a in guide.ALARM]
PROMPT_VERSION = "triage-model-v1"
SPLIT_FILE = ROOT / "data/train/sft_split.json"

SYSTEM = (
    "Je bent een triage-assistent voor een huisartsenwachtpost in Vlaanderen. Je leest het eerste bericht van een "
    "ouder of verzorger over een ziek kind en bepaalt hoe snel een zorgverlener het kind moet beoordelen. "
    "Antwoord uitsluitend met één JSON-object, zonder uitleg of markdown."
)


def user_prompt(age, text):
    scale = "\n".join(f"- {u['code']} ({u['naam']}): {u['definitie']} Tijdsaanduiding: {u['nts_tijd']}." for u in guide.URGENCY)
    alarms = "\n".join(f"- {code}: {naam}" for code, naam, *_ in guide.ALARM)
    return f"""Urgentieschaal:
{scale}

Alarmsymptomen (enkel coderen wat het bericht duidelijk beschrijft; niet vermeld = onbekend):
{alarms}

Leeftijd kind: {age}
Bericht: \"\"\"{text}\"\"\"

JSON-formaat:
{{"urgentie": "U1|U2|U3|U4|U5", "alarmsymptomen": ["A.."], "motivering": "één of twee zinnen"}}"""


def messages(age, text):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(age, text)}]


def render_prompt(tokenizer, age, text):
    return tokenizer.apply_chat_template(messages(age, text), tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def target_json(case):
    return json.dumps({"urgentie": case["urgentie"], "alarmsymptomen": case["alarm"], "motivering": case["motivering"]},
                      ensure_ascii=False)


# ---------------------------------------------------------------- parsing
FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
URG_RE = re.compile(r'"urgentie"\s*:\s*"(U[1-5])"')


def parse_output(text):
    """Strict parse. Returns {"urgentie", "alarmsymptomen", "motivering"} or None if the output is not exactly one
    JSON object with a valid urgency, a list of known A-codes and a non-empty string rationale.
    An empty think block and a markdown code fence around the object are tolerated."""
    s = FENCE_RE.sub("", THINK_RE.sub("", text).strip()).strip()
    try:
        obj = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(obj, dict) or set(obj) != {"urgentie", "alarmsymptomen", "motivering"}:
        return None
    alarms = obj["alarmsymptomen"]
    if obj["urgentie"] not in LEVELS or not isinstance(alarms, list) or not all(a in ALARM_CODES for a in alarms):
        return None
    if not isinstance(obj["motivering"], str) or not obj["motivering"].strip():
        return None
    return {"urgentie": obj["urgentie"], "alarmsymptomen": sorted(set(alarms)), "motivering": obj["motivering"]}


def lenient_urgency(text):
    """Fallback for evaluation only: an urgency field anywhere in the output, else None."""
    m = URG_RE.search(text)
    return m.group(1) if m else None


# ---------------------------------------------------------------- data
def load_train_split(part):
    """part = 'train' | 'silver_val' (stratified split of data/train/train_final.jsonl, see make_dev_split.py)."""
    split = json.load(open(SPLIT_FILE))
    ids = set(split["train_ids" if part == "train" else "val_ids"])
    out = []
    for line in open(ROOT / split["source"]):
        r = json.loads(line)
        if r["train_id"] in ids:
            out.append({"id": r["train_id"], "leeftijd": r["leeftijd_kind"], "bericht": r["bericht"],
                        "urgentie": r["urgentie"], "alarm": sorted(r["alarmsymptomen_aanwezig"]),
                        "motivering": r["motivering"], "subset": "silver"})
    return out


def _gold_alarm(codes):
    return sorted(codes) if isinstance(codes, list) else None  # free text / not filled -> unknown


def load_dev(allow_unreviewed=False):
    meta = json.load(open(ROOT / "data/dev_metadata.json"))["cases"]
    path = ROOT / "data/reviewed/dev_reviewed.json"
    reviewed = json.load(open(path)) if path.exists() else None
    if reviewed is None and not allow_unreviewed:
        sys.exit(f"{path} not found (run process_reviews.py first) or pass --allow-unreviewed-dev")
    out, skipped = [], {}
    for m in meta:
        if reviewed is not None:
            label = reviewed.get(m["dev_id"], {}).get("reviewed_label")
            gold = (label or {}).get("urgentie"), _gold_alarm((label or {}).get("alarmsymptomen_aanwezig"))
            subset = "dev_reviewed"
        else:
            p = m["ai_proposal"]
            gold = p["voorstel_urgentie"], sorted(c["code"] for c in p["voorstel_alarmsymptomen_aanwezig"])
            subset = "dev_unreviewed_ai_proposal"
        if gold[0] not in LEVELS:
            skipped[str(gold[0])] = skipped.get(str(gold[0]), 0) + 1
            continue
        out.append({"id": m["dev_id"], "leeftijd": m["leeftijd_kind"], "bericht": m["beschrijving_ouder"],
                    "urgentie": gold[0], "alarm": gold[1], "subset": subset})
    return out, skipped


def load_test(labels=True):
    """Gold: adjudicated label for the blind-50, clinician-reviewed label for the AI-assisted-150.
    Cases without a label or with 'Niet betrouwbaar te bepalen' are skipped and counted.
    labels=False: all 200 cases without gold (predictions only; score later with evaluate.py --rescore)."""
    meta = json.load(open(ROOT / "data/test_metadata.json"))["cases"]
    if not labels:
        return [{"id": m["test_id"], "leeftijd": m["leeftijd_kind"], "bericht": m["beschrijving_ouder"],
                 "urgentie": None, "alarm": None, "subset": "blind50" if m["is_blind_shared"] else "assisted150"}
                for m in meta], {}
    reviewed = json.load(open(ROOT / "data/reviewed/test_reviewed.json"))
    out, skipped = [], {}
    for m in meta:
        rec = reviewed.get(m["test_id"], {})
        label = rec.get("adjudicated_label") if m["is_blind_shared"] else rec.get("reviewed_label")
        urg = (label or {}).get("urgentie")
        if urg not in LEVELS:
            skipped[str(urg)] = skipped.get(str(urg), 0) + 1
            continue
        out.append({"id": m["test_id"], "leeftijd": m["leeftijd_kind"], "bericht": m["beschrijving_ouder"],
                    "urgentie": urg, "alarm": _gold_alarm(label.get("alarmsymptomen_aanwezig")),
                    "subset": "blind50" if m["is_blind_shared"] else "assisted150"})
    return out, skipped


def load_eval_split(name, final=False, allow_unreviewed_dev=False, labels=True):
    if name == "silver_val":
        return load_train_split("silver_val"), {}
    if name == "dev":
        return load_dev(allow_unreviewed_dev)
    if name == "test":
        if not final:
            sys.exit("The test set is only used in the final run: pass --final.")
        return load_test(labels)
    sys.exit(f"unknown split {name}")
