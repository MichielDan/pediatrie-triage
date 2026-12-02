"""Build the manual-check workbook for the synthetic TRAINING vignettes (building block 2: >=100 hand-checked).

Stratified random sample (seed 42) of N_PER_LEVEL accepted vignettes per urgency from data/train/train_final.jsonl.
Checked by the project team, who are NOT clinicians: the check covers data quality and whether the silver label is
consistent with the text and the written rules of guide v0.1 (no clinical judgement). Doubtful rows can go to the
pediatrician. Sheets: team instruction, the 120 rows, the urgency scale and the alarm codes (both from src/guide.py).
Outputs: review/train_handcontrole.xlsx and data/train/handcheck_sample.json (sampled ids + sampling settings).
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
    "bericht_bruikbaar": ["Ja", "Nee - onrealistisch", "Nee - onduidelijk of tegenstrijdig", "Nee - taal/stijl",
                          "Nee - verraadt het label", "Nee - anders"],
    "codes_oordeel": ["Akkoord", "Code(s) te veel", "Code(s) ontbreken", "Beide"],
    "motivering_klopt": ["Ja", "Nee - verzint feiten", "Nee - spreekt bericht tegen"],
    "urgentie_signaal": ["Consistent", "Lijkt inconsistent", "Kan ik niet beoordelen"],
}
INTRO = [
    ("Handcontrole synthetische trainingsvignetten — projectteam (geen klinische beoordeling)", True),
    (f"Steekproef van {N_PER_LEVEL} vignetten per urgentie (seed {SEED}) uit de aanvaarde trainingsset. Het label is "
     "zilver: het generatiedoel, bevestigd door een blind LLM-label. Het is niet door een clinicus beoordeeld.", False),
    ("Lees eerst het tabblad ‘Instructie_team’. Vul per rij de vier gele keuzekolommen en ‘beoordelaar’ in. Leeg betekent "
     "‘nog niet gecontroleerd’. Naslag: tabbladen ‘Urgentieschaal’ en ‘Codes’.", False),
]
TEAM_INSTRUCTION = [
    ("Instructie voor het projectteam — handcontrole van de trainingsvignetten", True),
    ("Wat dit is. Een controle van de datakwaliteit en van de vraag of het zilverlabel past bij de tekst. Het is GEEN "
     "klinische beoordeling: wij zijn geen clinici. De labels blijven ‘zilver’ (LLM) en worden zo gerapporteerd.", False),
    ("Hoe. Je beoordeelt de tekst, niet de patiënt. Gebruik enkel wat er letterlijk in het bericht staat, samen met de "
     "omschrijvingen op de tabbladen ‘Urgentieschaal’ en ‘Codes’ (uit handleiding v0.1). Wat niet vermeld is, is onbekend — "
     "niet afwezig. Twijfel je, kies dan de twijfeloptie: dat is een geldig antwoord, gok niet.", False),
    ("1. bericht_bruikbaar — Klinkt dit als een echt eerste bericht van een ouder of verzorger? "
     "‘Nee - onrealistisch’: medisch jargon, een opsomming als checklist, een onmogelijk verloop. "
     "‘Nee - onduidelijk of tegenstrijdig’: leeftijd in de tekst ≠ leeftijd_kind, tegenstrijdige informatie. "
     "‘Nee - taal/stijl’: Engels, geen Nederlands/Vlaams, afgebroken tekst. "
     "‘Nee - verraadt het label’: noemt een urgentiecode, ‘triage’ of zegt letterlijk hoe dringend het is. "
     "‘Nee - anders’: leg uit in ‘opmerking’.", False),
    ("2. codes_oordeel — Kijk per code of het signaal echt in het bericht staat (vergelijk met ‘Bewoording ouder’ en de "
     "drempel op ‘Codes’, bv. A09 = leeftijd én gemeten temperatuur). ‘Code(s) te veel’: een code zonder steun in de tekst. "
     "‘Code(s) ontbreken’: een signaal uit de lijst staat duidelijk in het bericht maar heeft geen code. Een code bij "
     "‘afwezig’ mag alleen als de ouder het uitdrukkelijk ontkent (‘geen vlekjes’).", False),
    ("3. motivering_klopt — Gebruikt de motivering alleen feiten uit het bericht? ‘Nee - verzint feiten’: noemt iets dat "
     "niet in het bericht staat. ‘Nee - spreekt bericht tegen’: zegt het omgekeerde van wat de ouder schrijft.", False),
    ("4. urgentie_signaal — Vergelijk het bericht met de omschrijving en het voorbeeld van het zilverniveau en de "
     "niveaus erboven en eronder (‘Urgentieschaal’). ‘Consistent’: het bericht past bij die omschrijving. "
     "‘Lijkt inconsistent’: het bericht past duidelijk beter bij een ander niveau, bv. een alarmsymptoom uit de lijst bij "
     "een U4/U5-label, of een kind dat normaal speelt en eet met een U1-label; schrijf in ‘opmerking’ welk niveau en waarom. "
     "‘Kan ik niet beoordelen’: het hangt af van klinische kennis. ‘Lijkt inconsistent’ betekent ‘voorleggen aan de "
     "pediater’, niet ‘het label is fout’: een alarmsymptoom is volgens de handleiding geen automatische urgentie.", False),
    ("Werkwijze. Verdeel de rijen (bv. elk 60) en vul ‘beoordelaar’ in (initialen). Reken op 1–2 minuten per rij. "
     "Bewaar de ingevulde kopie als review/ingevuld/train_handcontrole.xlsx (het origineel niet overschrijven) en draai "
     "daarna python src/process_train_check.py.", False),
    ("Daarna. Rijen met ‘Lijkt inconsistent’ of ‘Kan ik niet beoordelen’ komen op een korte lijst die we kunnen voorleggen "
     "aan de pediater. Er wordt niets automatisch uit de trainingsset verwijderd; dat beslissen we samen op basis van "
     "data/train/handcheck_results.json.", False),
]
COLS = ["train_id", "leeftijd_kind", "bericht", "urgentie (zilver)", "alarmsymptomen_aanwezig",
        "alarmsymptomen_afwezig", "voldoende_informatie", "motivering",
        "bericht_bruikbaar", "codes_oordeel", "motivering_klopt", "urgentie_signaal", "opmerking", "beoordelaar"]
JUDGE_COLS = ["bericht_bruikbaar", "codes_oordeel", "motivering_klopt", "urgentie_signaal"]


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
    ins = wb.active
    ins.title = "Instructie_team"
    for i, (text, bold) in enumerate(TEAM_INSTRUCTION, 1):
        c = ins.cell(i, 1, text)
        c.font, c.alignment = Font(bold=bold, size=13 if i == 1 else 11), WRAP
        ins.row_dimensions[i].height = 20 if i == 1 else 15 * (len(text) // 105 + 2)
    set_widths(ins, [120])

    ws = wb.create_sheet(f"Handcontrole_{len(sample)}")
    hr = instruction_block(ws, INTRO, len(COLS))
    header(ws, hr, COLS)
    n_given = 8
    for i, r in enumerate(sample, hr + 1):
        vals = [r["train_id"], r["leeftijd_kind"], r["bericht"], r["urgentie"], codes(r["alarmsymptomen_aanwezig"]),
                codes(r["alarmsymptomen_afwezig"]), r["voldoende_informatie"], r["motivering"]]
        for c, v in enumerate(vals + [None] * (len(COLS) - n_given), 1):
            cell = ws.cell(i, c, v)
            cell.alignment, cell.border = WRAP, BORDER
            if c >= 4:
                cell.fill = F_PROP if c <= n_given else F_EDIT
    last = hr + len(sample)
    for k in JUDGE_COLS:
        letter = openpyxl.utils.get_column_letter(COLS.index(k) + 1)
        add_list_dv(ws, CHOICES[k], [f"{letter}{hr + 1}:{letter}{last}"])
    widths = [12, 11, 60, 11, 26, 22, 11, 40, 20, 16, 18, 18, 30, 12]
    set_widths(ws, widths)
    fit_heights(ws, hr + 1, widths)
    ws.freeze_panes = ws.cell(hr + 1, 4)
    ws.auto_filter.ref = f"A{hr}:{openpyxl.utils.get_column_letter(len(COLS))}{last}"

    us = wb.create_sheet("Urgentieschaal")
    header(us, 1, ["code", "naam", "definitie", "voorbeeld", "indicatieve tijd (NTS)"])
    for i, u in enumerate(guide.URGENCY, 2):
        for c, v in enumerate((u["code"], u["naam"], u["definitie"], u["voorbeeld"], u["nts_tijd"]), 1):
            us.cell(i, c, v).alignment = WRAP
    note_row = len(guide.URGENCY) + 3
    for j, note in enumerate(guide.URGENCY_NOTES):
        us.cell(note_row + j, 1, "• " + note).alignment = WRAP
        us.merge_cells(start_row=note_row + j, start_column=1, end_row=note_row + j, end_column=5)
    us.cell(note_row + len(guide.URGENCY_NOTES) + 1, 1,
            f"Bron: handleiding v{guide.VERSION} (concept, niet klinisch gevalideerd). ‘Uw klinisch oordeel’ in de "
            "handleiding is bedoeld voor de pediaters; het team kiest bij twijfel ‘Kan ik niet beoordelen’.").font = Font(italic=True)
    us_widths = [7, 18, 55, 60, 26]
    set_widths(us, us_widths)
    fit_heights(us, 2, us_widths)

    cs = wb.create_sheet("Codes")
    header(cs, 1, ["code", "naam", "bewoording_ouder", "leeftijd_context", "drempel"])
    for i, (code, naam, wording, ctx, threshold, *_) in enumerate(guide.ALARM, 2):
        for c, v in enumerate((code, naam, wording, ctx, threshold), 1):
            cs.cell(i, c, v).alignment = WRAP
    cs_widths = [7, 30, 50, 55, 30]
    set_widths(cs, cs_widths)
    fit_heights(cs, 2, cs_widths)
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
