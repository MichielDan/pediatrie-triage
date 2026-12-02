"""Build the manual-check workbook for the synthetic TRAINING vignettes (building block 2: >=100 hand-checked).

Stratified random sample (seed 42) of N_PER_LEVEL accepted vignettes per urgency from data/train/train_final.jsonl.
Checked by the project team (not a clinical review). Outputs: review/train_handcontrole.xlsx and
data/train/handcheck_sample.json (sampled ids + sampling settings).
"""
import json
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import openpyxl
from openpyxl.styles import Font

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guide  # noqa: E402
from build_workbooks import (BORDER, F_EDIT, F_PROP, WRAP, add_list_dv, fit_heights, header,  # noqa: E402
                             instruction_block, set_widths)

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
N_PER_LEVEL = 24
LEVELS = ["U1", "U2", "U3", "U4", "U5"]
NAMES = {a[0]: a[1] for a in guide.ALARM}
CHOICES = {
    "bericht_bruikbaar": ["Ja", "Nee - onrealistisch", "Nee - onduidelijk of tegenstrijdig", "Nee - taal/stijl", "Nee - anders"],
    "urgentie_oordeel": ["Akkoord", "Te hoog", "Te laag", "Onzeker"],
    "codes_oordeel": ["Akkoord", "Code(s) te veel", "Code(s) ontbreken", "Beide"],
}
INTRO = [
    ("Handcontrole synthetische trainingsvignetten — projectteam (geen klinische beoordeling)", True),
    (f"Steekproef van {N_PER_LEVEL} vignetten per urgentie (seed {SEED}) uit de aanvaarde trainingsset. Het label is "
     "zilver: het generatiedoel, bevestigd door een blind LLM-label. Het is niet door een clinicus beoordeeld.", False),
    ("Vul per rij de gele kolommen in. Leeg betekent ‘nog niet gecontroleerd’. Gebruik handleiding v0.1 als referentie; "
     "codebetekenissen staan op het tabblad ‘Codes’.", False),
]
COLS = ["train_id", "leeftijd_kind", "bericht", "urgentie (zilver)", "alarmsymptomen_aanwezig",
        "alarmsymptomen_afwezig", "voldoende_informatie", "motivering",
        "bericht_bruikbaar", "urgentie_oordeel", "codes_oordeel", "opmerking", "beoordelaar"]


def codes(lst):
    return "; ".join(f"{c} {NAMES[c]}" for c in lst) if lst else "Geen"


def main():
    rows = [json.loads(l) for l in open(ROOT / "data/train/train_final.jsonl", encoding="utf-8")]
    by = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["train_id"]):
        by[r["urgentie"]].append(r)
    rng = random.Random(SEED)
    sample = [r for lv in LEVELS for r in rng.sample(by[lv], N_PER_LEVEL)]
    rng.shuffle(sample)  # mixed order so reviewers do not see blocks per level

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = f"Handcontrole_{len(sample)}"
    hr = instruction_block(ws, INTRO, len(COLS))
    header(ws, hr, COLS)
    for i, r in enumerate(sample, hr + 1):
        vals = [r["train_id"], r["leeftijd_kind"], r["bericht"], r["urgentie"], codes(r["alarmsymptomen_aanwezig"]),
                codes(r["alarmsymptomen_afwezig"]), r["voldoende_informatie"], r["motivering"]]
        for c, v in enumerate(vals + [None] * 5, 1):
            cell = ws.cell(i, c, v)
            cell.alignment, cell.border = WRAP, BORDER
            if c >= 4:
                cell.fill = F_PROP if c <= 8 else F_EDIT
    last = hr + len(sample)
    for col, key in ((9, "bericht_bruikbaar"), (10, "urgentie_oordeel"), (11, "codes_oordeel")):
        letter = "IJK"[col - 9]
        add_list_dv(ws, CHOICES[key], [f"{letter}{hr + 1}:{letter}{last}"])
    widths = [12, 11, 60, 11, 26, 22, 11, 40, 20, 14, 16, 30, 12]
    set_widths(ws, widths)
    fit_heights(ws, hr + 1, widths)
    ws.freeze_panes = ws.cell(hr + 1, 4)
    ws.auto_filter.ref = f"A{hr}:{openpyxl.utils.get_column_letter(len(COLS))}{last}"

    cs = wb.create_sheet("Codes")
    header(cs, 1, ["code", "naam", "leeftijd_context"])
    for i, (code, naam, _, ctx, *_) in enumerate(guide.ALARM, 2):
        for c, v in enumerate((code, naam, ctx), 1):
            cs.cell(i, c, v).alignment = WRAP
    set_widths(cs, [8, 40, 90])
    cs.cell(len(guide.ALARM) + 3, 1, f"Bron: handleiding v{guide.VERSION} (concept, niet klinisch gevalideerd).").font = Font(italic=True)

    out = ROOT / "review/train_handcontrole.xlsx"
    wb.save(out)
    json.dump({"created_at": datetime.now(timezone.utc).isoformat(), "seed": SEED, "per_level": N_PER_LEVEL,
               "source": "data/train/train_final.jsonl", "n_source": len(rows),
               "ids": [r["train_id"] for r in sample]},
              open(ROOT / "data/train/handcheck_sample.json", "w"), ensure_ascii=False, indent=1)
    print(f"{len(sample)} rows -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
