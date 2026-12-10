"""Error analysis of one system: group its urgency and alarm errors by type, with examples for the pediatrician.

Usage: python src/error_analysis.py --split test --final [--system sft] [--examples 3]
Reads results/<split>/<system>_s*.predictions.jsonl (or <system>.predictions.jsonl); default system = trained system with the
lowest mean cost in results/<split>/summary.json. Only cases with gold are used (test: the clinician-reviewed assisted cases
until the blind-50 are adjudicated). A case counts as an error when the urgency or the alarm codes are wrong in at
least one seed; "consistent" = wrong in every seed (stable model behaviour rather than seed noise).
Types (a case can have several): severe under-triage (gold U1-U2 predicted less urgent), other under-triage,
over-triage, invalid JSON, missed / spurious alarm codes, and context tags: too little information (test/dev gold
voldoende_informatie = Nee), candidate topic outside A01-A23 (keywords from pediatrician 1's feedback, to check
by hand), explicit 'geen' and '?' in the message (known generation cues).
Outputs results/<split>/error_analysis_<system>.md (counts + examples) and .csv (one row per error case, with
empty columns for the manual type and the pediatrician's comment). Test output contains case text: keep it local.
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reward import load_costs  # noqa: E402
from triage_task import LEVELS, ROOT, load_eval_split  # noqa: E402

# pediatrician 1: head trauma criteria, diabetes signs, arterial bleeding / major trauma, large burn, bradypnoea
OUTSIDE_GUIDE = re.compile(r"\b(val|gevallen|viel|hoofd\w*|buil|bult|hematoom|dorst|drinkt (heel |zo )?veel|plast "
                           r"(heel |zo )?veel|bedplas\w*|bloed\w*|brand\w*|verbrand\w*|trauma|ongeval)\b", re.I)
TYPES = {
    "ondertriage_u1u2": "Ernstige ondertriage (gold U1–U2, voorspeld minder dringend)",
    "ondertriage": "Andere ondertriage (minder dringend dan gold)",
    "overtriage": "Overtriage (dringender dan gold)",
    "ongeldig": "Geen geldige JSON",
    "alarm_gemist": "Gemiste alarmcode(s)",
    "alarm_onterecht": "Onterechte alarmcode(s)",
    "te_weinig_info": "Pediater: te weinig informatie",
    "buiten_handleiding": "Kandidaat buiten A01–A23 (nalezen)",
    "cue_geen": "Expliciet 'geen' in het bericht",
    "cue_vraagteken": "'?' in het bericht",
}
URGENCY_TYPES = ["ondertriage_u1u2", "ondertriage", "overtriage"]


def motivering(raw):
    try:
        return json.loads(raw).get("motivering", "")
    except (json.JSONDecodeError, AttributeError):
        return raw.strip()[:300]


def pick_system(d):
    summary = d / "summary.json"
    if not summary.exists():
        sys.exit(f"{summary} not found: pass --system")
    systems = {k: v for k, v in json.load(open(summary))["systems"].items() if k not in ("zeroshot", "ref8b4bit")}
    return min(systems, key=lambda s: systems[s]["subsets"]["all"]["mean_cost"]["mean"])


def reviewed_extras(split):
    reviewed = json.load(open(ROOT / f"data/reviewed/{split}_reviewed.json"))
    out = {}
    for tid, rec in reviewed.items():
        label = rec.get("adjudicated_label") or rec.get("reviewed_label") or {}
        out[tid] = {"te_weinig_info": label.get("voldoende_informatie") == "Nee",
                    "opmerking": rec.get("opmerking") if rec.get("opmerking") not in (None, "None") else ""}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--system")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--costs")
    args = ap.parse_args()
    d = ROOT / "results" / args.split
    system = args.system or pick_system(d)
    files = sorted(d.glob(f"{system}_s*.predictions.jsonl")) or sorted(d.glob(f"{system}.predictions.jsonl"))
    if not files:
        sys.exit(f"no predictions for {system} in {d}")
    costs = load_costs(args.costs)
    cases = {c["id"]: c for c in load_eval_split(args.split, final=args.final, labels=False)[0]}
    extras = reviewed_extras(args.split) if args.split in ("test", "dev") else {}

    runs = [{r["id"]: r for r in map(json.loads, open(f)) if r["gold"] is not None} for f in files]
    ids = sorted(set.intersection(*(set(r) for r in runs)))
    if not ids:
        sys.exit("no cases with gold: run the rescore first")
    errors = []
    for cid in ids:
        rows = [run[cid] for run in runs]
        gold, gold_alarm = rows[0]["gold"], rows[0]["gold_alarm"]
        g = LEVELS.index(gold)
        types, wrong = Counter(), 0
        for r in rows:
            p = LEVELS.index(r["pred"])
            missed = set(gold_alarm or []) - set(r["pred_alarm"])
            spurious = set(r["pred_alarm"]) - set(gold_alarm or []) if gold_alarm is not None else set()
            t = set()
            if p > g:
                t.add("ondertriage_u1u2" if g <= 1 else "ondertriage")
            elif p < g:
                t.add("overtriage")
            if not r["valid"]:
                t.add("ongeldig")
            if missed:
                t.add("alarm_gemist")
            if spurious:
                t.add("alarm_onterecht")
            wrong += bool(t)
            types.update(t)
        if not wrong:
            continue
        case = cases[cid]
        tags = set(types)
        if extras.get(cid, {}).get("te_weinig_info"):
            tags.add("te_weinig_info")
        if OUTSIDE_GUIDE.search(case["bericht"]):
            tags.add("buiten_handleiding")
        if re.search(r"\bgeen\b", case["bericht"], re.I):
            tags.add("cue_geen")
        if "?" in case["bericht"]:
            tags.add("cue_vraagteken")
        errors.append({
            "id": cid, "subset": rows[0]["subset"], "leeftijd": case["leeftijd"], "bericht": case["bericht"],
            "gold": gold, "gold_alarm": gold_alarm, "preds": [r["pred"] for r in rows],
            "pred_alarms": [r["pred_alarm"] for r in rows], "motivering": motivering(rows[0]["raw"]),
            "cost": sum(costs[g][LEVELS.index(r["pred"])] for r in rows) / len(rows),
            "urgency_wrong": sum(r["pred"] != gold for r in rows), "consistent": wrong == len(rows),
            "types": sorted(tags, key=list(TYPES).index), "opmerking": extras.get(cid, {}).get("opmerking", ""),
        })
    errors.sort(key=lambda e: (-e["cost"], e["id"]))

    by_type = defaultdict(list)
    for e in errors:
        for t in e["types"]:
            by_type[t].append(e)
    n_urg = sum(e["urgency_wrong"] > 0 for e in errors)
    out = [f"# Foutenanalyse: {system} op {args.split}", "",
           f"{len(ids)} casussen met gold, {len(files)} seed(s). **{len(errors)} foutcasussen** (urgentie of alarmcodes "
           f"fout in minstens één seed), waarvan {n_urg} met een urgentiefout en "
           f"{sum(e['consistent'] for e in errors)} consistent fout in elke seed.", "",
           "| Type | casussen | consistent | gem. kost |", "| --- | --- | --- | --- |"]
    for t, label in TYPES.items():
        es = by_type.get(t, [])
        if es:
            out.append(f"| {label} | {len(es)} | {sum(e['consistent'] for e in es)} | "
                       f"{sum(e['cost'] for e in es) / len(es):.1f} |")
    conf = Counter((e["gold"], p) for e in errors for p in e["preds"] if p != e["gold"])
    out += ["", "Urgentiefouten (gold → voorspeld, over alle seeds):", "",
            "| gold \\ voorspeld | " + " | ".join(LEVELS) + " |", "| --- " * 6 + "|"]
    out += [f"| {g} | " + " | ".join(str(conf.get((g, p), "")) for p in LEVELS) + " |" for g in LEVELS]
    out += ["", "Contexttags (buiten handleiding, 'geen', '?') zijn automatische kandidaten: nalezen en in de csv "
            "het handmatige fouttype invullen.", ""]
    for t, label in TYPES.items():
        es = by_type.get(t, [])
        if not es:
            continue
        out += [f"## {label} ({len(es)})", ""]
        for e in es[:args.examples]:
            alarm = " / ".join(",".join(a) or "–" for a in e["pred_alarms"])
            out += [f"**{e['id']}** · {e['leeftijd']} · gold {e['gold']} {','.join(e['gold_alarm'] or []) or '–'} · "
                    f"voorspeld {'/'.join(e['preds'])} ({alarm}) · kost {e['cost']:.0f}", "",
                    f"> {e['bericht']}", "", f"Model: {e['motivering']}", ""]
            if e["opmerking"]:
                out += [f"Pediater: {e['opmerking']}", ""]
    md = d / f"error_analysis_{system}.md"
    md.write_text("\n".join(out) + "\n")
    with open(d / f"error_analysis_{system}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "subset", "leeftijd", "gold", "gold_alarm", "voorspeld", "voorspeld_alarm", "kost",
                    "consistent", "types", "bericht", "motivering_model", "opmerking_pediater1",
                    "fouttype_handmatig", "commentaar_pediater"])
        for e in errors:
            w.writerow([e["id"], e["subset"], e["leeftijd"], e["gold"], ",".join(e["gold_alarm"] or []),
                        "/".join(e["preds"]), " / ".join(",".join(a) for a in e["pred_alarms"]), f"{e['cost']:.1f}",
                        e["consistent"], ",".join(e["types"]), e["bericht"], e["motivering"], e["opmerking"], "", ""])
    print(f"{system}: {len(errors)} error cases of {len(ids)} ({n_urg} urgency) -> {md}")
    if len(errors) < 50:
        print("fewer than 50 errors: add a second system (e.g. --system grpo) to reach the plan's >=50")


if __name__ == "__main__":
    main()
