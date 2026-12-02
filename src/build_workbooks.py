"""Build the three reviewer workbooks (Dutch) from metadata and the guide.

review/triage_pediater_1.xlsx  Kostenmatrix_Voorstel, Handleiding_Alarmsymptomen, Testset_200
review/triage_pediater_2.xlsx  Handleiding_Alarmsymptomen, Testset_50_Blind (no AI content at all)
review/dev_pediater.xlsx       Devset_50
All review cells are written empty. Blind rows never receive proposal values.
"""
import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guide  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "review"

URG = ["U1", "U2", "U3", "U4", "U5", "Niet betrouwbaar te bepalen"]
STATUS = ["Akkoord", "Aangepast", "Niet beoordeelbaar"]
JN = ["Ja", "Nee"]
BLIND = "Blind (onafhankelijk)"
ASSIST = "AI-ondersteund"

F_HEAD = PatternFill("solid", fgColor="1F3864")
F_GROUP = PatternFill("solid", fgColor="D6DCE4")
F_PROP = PatternFill("solid", fgColor="DDEBF7")    # AI proposal (read-only)
F_EDIT = PatternFill("solid", fgColor="FFF2CC")    # to be filled in by the pediatrician
F_NA = PatternFill("solid", fgColor="E7E6E6")      # not used in this row's workflow
F_CASE = PatternFill("solid", fgColor="FFFFFF")
F_WARN = PatternFill("solid", fgColor="FCE4D6")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP = Alignment(wrap_text=True, vertical="top")
SYMPTOM_HELP = ("Codes uit de handleiding, gescheiden door ';' (bv. A05; A09). "
                "Vul 'Geen' in als er geen relevante symptomen zijn. Leeg = nog niet ingevuld.")
HDR_FONT = Font(bold=True, color="FFFFFF")

AI_INSTRUCTION = ("Lees de casus en het AI-voorstel. Klopt het voorstel, kies dan alleen ‘Akkoord’. Wilt u iets wijzigen, "
                  "vul uitsluitend de betreffende correctievelden in en kies ‘Aangepast’. U hoeft ongewijzigde informatie "
                  "niet over te schrijven. Gebruik ‘Niet beoordeelbaar’ bij een onbruikbare of tegenstrijdige casus; "
                  "ontbrekende klinische informatie kan apart worden aangegeven.")
BLIND_INSTRUCTION = ("Blinde casussen: beoordeel zelfstandig en zonder overleg.Vul urgentie, aanwezige en "
                     "expliciet afwezige alarmsymptomen en voldoende informatie in. ‘Geen’ is een geldig antwoord; leeg betekent "
                     "‘nog niet beoordeeld’.")


def fmt_codes(lst):
    return "; ".join(f"{c['code']} {c['label']}" for c in lst) if lst else "Geen"


def set_widths(ws, widths):
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w


def fit_widths(ws, header_row, first_data_row, max_widths, min_w=10):
    """Content-fitted widths, capped per column."""
    widths = []
    for col in range(1, ws.max_column + 1):
        longest = max((len(str(ws.cell(r, col).value or "")) for r in range(header_row, ws.max_row + 1)), default=0)
        widths.append(max(min_w, min(longest + 2, max_widths.get(col, 30))))
    set_widths(ws, widths)
    return widths


def fit_heights(ws, first_row, widths, base=15):
    for r in range(first_row, ws.max_row + 1):
        lines = 1
        for c, w in enumerate(widths, 1):
            v = ws.cell(r, c).value
            if v:
                est = sum(max(1, -(-len(part) // max(1, int(w * 1.1)))) for part in str(v).split("\n"))
                lines = max(lines, est)
        ws.row_dimensions[r].height = min(409, base * lines + 4)


def instruction_block(ws, lines, ncols):
    for i, (text, bold) in enumerate(lines, 1):
        ws.cell(i, 1, text).font = Font(bold=bold, size=12 if i == 1 else 11)
        ws.cell(i, 1).alignment = Alignment(wrap_text=True, vertical="top")
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=ncols)
        ws.row_dimensions[i].height = 18 if i == 1 else max(18, 15 * (len(text) // 160 + 1))
    return len(lines) + 1


def header(ws, row, names):
    for c, n in enumerate(names, 1):
        cell = ws.cell(row, c, n)
        cell.font = HDR_FONT
        cell.fill = F_HEAD
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        cell.border = BORDER
    ws.row_dimensions[row].height = 32


def group_row(ws, row, groups):
    for start, end, label in groups:
        ws.cell(row, start, label).font = Font(bold=True)
        for c in range(start, end + 1):
            ws.cell(row, c).fill = F_GROUP
            ws.cell(row, c).border = BORDER
        if end > start:
            ws.merge_cells(start_row=row, start_column=start, end_row=row, end_column=end)
        ws.cell(row, start).alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def add_list_dv(ws, values, ranges, prompt=None):
    if not ranges:
        return
    dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Ongeldige keuze", error="Kies een waarde uit de lijst.")
    if prompt:
        dv.promptTitle, dv.prompt, dv.showInputMessage = "Invulhulp", prompt, True
    ws.add_data_validation(dv)
    for r in ranges:
        dv.add(r)


def add_prompt_dv(ws, ranges, prompt):
    if not ranges:
        return
    dv = DataValidation(type="custom", formula1="TRUE", allow_blank=True, showInputMessage=True,
                        promptTitle="Invulhulp", prompt=prompt[:250])
    ws.add_data_validation(dv)
    for r in ranges:
        dv.add(r)


def legend(ws, row, col):
    items = [(F_PROP, "AI-voorstel (alleen lezen)"), (F_EDIT, "In te vullen door u"), (F_NA, "Niet van toepassing in deze rij")]
    for i, (fill, label) in enumerate(items):
        ws.cell(row, col + 2 * i).fill = fill
        ws.cell(row, col + 2 * i).border = BORDER
        ws.cell(row, col + 2 * i + 1, label).font = Font(italic=True, size=9)


# ---------------------------------------------------------------- guide sheet
def guide_sheet(wb):
    d = guide.as_dict()
    ws = wb.create_sheet("Handleiding_Alarmsymptomen")
    ncols = 7
    r = instruction_block(ws, [
        (f"Annotatiehandleiding pediatrische triage — versie {d['versie']}", True),
        (d["status"], True),
        ("Beide pediaters gebruiken dezelfde, afgesproken versie. Beoordeel de handleiding één keer in haar geheel via het veld "
         "‘Beoordeling_handleiding’. Wilt u iets wijzigen, vul dan enkel de correctiekolom in naast de betreffende regel. "
         "Ongewijzigde regels hoeft u niet afzonderlijk goed te keuren.", False),
    ], ncols)
    ws.cell(r, 1, "Beoordeling_handleiding").font = Font(bold=True)
    ws.cell(r, 2).fill = F_EDIT
    ws.cell(r, 2).border = BORDER
    add_list_dv(ws, ["Akkoord", "Aanpassen"], [f"B{r}"], "Kies ‘Akkoord’ of ‘Aanpassen’ voor de hele handleiding.")
    ws.cell(r, 3, "(leeg = nog niet beoordeeld)").font = Font(italic=True, size=9)
    r += 2

    def section(title):
        nonlocal r
        ws.cell(r, 1, title).font = Font(bold=True, size=12)
        r += 1

    def table(cols, rows, edit_col=True):
        nonlocal r
        names = cols + (["Correctie (optioneel)"] if edit_col else [])
        header(ws, r, names)
        r += 1
        for row in rows:
            for c, v in enumerate(row, 1):
                cell = ws.cell(r, c, v)
                cell.alignment, cell.border = WRAP, BORDER
            if edit_col:
                cell = ws.cell(r, len(names))
                cell.fill, cell.border = F_EDIT, BORDER
            r += 1
        r += 1

    section("1. Setting")
    table(["Regel"], [[s] for s in d["setting"]])
    section("2. Urgentieschaal (project U1–U5)")
    table(["Code", "Naam", "NTS", "Definitie", "NTS-tijd (indicatief)", "Voorbeeld"],
          [[u["code"], u["naam"], u["nts"], u["definitie"], u["nts_tijd"], u["voorbeeld"]] for u in d["urgentieschaal"]])
    table(["Opmerking bij de schaal"], [[n] for n in d["urgentie_opmerkingen"]])
    section("3. Status van symptomen")
    table(["Status", "Uitleg"], [[s["status"], s["uitleg"]] for s in d["symptoomstatus"]])
    section("4. Voldoende informatie en invoer")
    table(["Regel"], [[s] for s in d["voldoende_informatie_en_invoer"]])
    section("5. Alarmsymptomen")
    ws.cell(r, 1, d["reikwijdte_nice"]).alignment = WRAP
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=ncols)
    ws.row_dimensions[r].height = 45
    ws.cell(r, 1).fill = F_WARN
    r += 1
    table(["Code", "Naam", "Bewoording ouder", "Leeftijd / context", "Drempel", "Bron"],
          [[a[f] for f in guide.ALARM_FIELDS] for a in d["alarmsymptomen"]])
    section("6. Bronnen")
    table(["Id", "Titel", "URL", "Versie / datum", "Geraadpleegd", "Archief"],
          [[s["id"], s["titel"], s["url"], s["versie"], s["geraadpleegd"], s["archief"]] for s in d["bronnen"]], edit_col=False)
    widths = [16, 26, 34, 48, 34, 44, 34]
    set_widths(ws, widths)
    fit_heights(ws, 5, widths)
    ws.freeze_panes = "A5"
    return ws


# ---------------------------------------------------------------- cost matrix
COSTS = [  # rows: reference U1..U5, cols: predicted U1..U5
    [0, 40, 70, 90, 100],
    [5, 0, 30, 60, 80],
    [10, 5, 0, 20, 40],
    [15, 10, 5, 0, 15],
    [15, 15, 10, 5, 0],
]


def cost_sheet(wb):
    ws = wb.create_sheet("Kostenmatrix_Voorstel", 0)
    r = instruction_block(ws, [
        ("Kostenmatrix — VOORSTEL — niet klinisch gevalideerd", True),
        ("Rijen = werkelijke (referentie)urgentie; kolommen = door het model voorspelde urgentie. Kosten zijn positief; "
         "0 = correct. Rechts boven de diagonaal = ondertriage (voorspelling minder dringend dan de referentie): deze kosten "
         "lopen op tot 100 voor U1 voorspeld als U5. Links onder de diagonaal = overtriage (voorspelling dringender dan nodig): "
         "voorgestelde kosten 5–15.", False),
        ("Bekijk de waarden en pas ze rechtstreeks aan in de gele cellen. Kies daarna één keer ‘Akkoord’ of ‘Aanpassen’ hieronder. "
         "‘Niet betrouwbaar te bepalen’ valt buiten de matrix en wordt apart gerapporteerd.", False),
    ], 7)
    r += 1
    ws.cell(r, 1, "Referentie ↓ / Voorspeld →").font = Font(bold=True)
    for j in range(5):
        c = ws.cell(r, j + 2, f"U{j + 1}")
        c.font, c.fill, c.border = HDR_FONT, F_HEAD, BORDER
        c.alignment = Alignment(horizontal="center")
    for i in range(5):
        c = ws.cell(r + 1 + i, 1, f"U{i + 1}")
        c.font, c.fill, c.border = HDR_FONT, F_HEAD, BORDER
        for j in range(5):
            c = ws.cell(r + 1 + i, j + 2, COSTS[i][j])
            c.alignment = Alignment(horizontal="center")
            c.border = BORDER
            c.fill = F_EDIT if i != j else F_GROUP
    r += 7
    ws.cell(r, 1, "Beoordeling_kostenmatrix").font = Font(bold=True)
    ws.cell(r, 2).fill, ws.cell(r, 2).border = F_EDIT, BORDER
    add_list_dv(ws, ["Akkoord", "Aanpassen"], [f"B{r}"], "Kies ‘Akkoord’ of ‘Aanpassen’ (na eventuele aanpassingen).")
    ws.cell(r + 1, 1, "Opmerking (optioneel)").font = Font(bold=True)
    ws.merge_cells(start_row=r + 1, start_column=2, end_row=r + 1, end_column=7)
    ws.cell(r + 1, 2).fill, ws.cell(r + 1, 2).border = F_EDIT, BORDER
    ws.row_dimensions[r + 1].height = 45
    set_widths(ws, [30, 12, 12, 12, 12, 12, 30])
    for i in (2, 3):
        ws.row_dimensions[i].height = 62
    return ws


# ---------------------------------------------------------------- case sheets
P1_COLS = ["test_id", "leeftijd_kind", "beschrijving_ouder", "beoordelingswijze",
           "voorstel_urgentie", "voorstel_alarmsymptomen_aanwezig", "voorstel_alarmsymptomen_afwezig",
           "voorstel_voldoende_informatie", "voorstel_vervolgvraag", "redenering",
           "beoordeling_p1", "correctie_urgentie_p1", "correctie_alarmsymptomen_aanwezig_p1",
           "correctie_alarmsymptomen_afwezig_p1", "correctie_voldoende_informatie_p1",
           "urgentie_pediater_1", "alarmsymptomen_aanwezig_p1", "alarmsymptomen_afwezig_p1", "voldoende_informatie_p1",
           "opmerking_p1"]


def proposal_values(c):
    p = c["ai_proposal"]
    return [p["voorstel_urgentie"], fmt_codes(p["voorstel_alarmsymptomen_aanwezig"]),
            fmt_codes(p["voorstel_alarmsymptomen_afwezig"]), p["voorstel_voldoende_informatie"],
            p["voorstel_vervolgvraag"], p["redenering"]]


def p1_sheet(wb, cases):
    ws = wb.create_sheet("Testset_200")
    n = len(P1_COLS)
    hr = instruction_block(ws, [
        (f"Testset — 200 casussen (handleiding versie {guide.VERSION})", True),
        ("Volgorde: werk eerst de 50 blinde casussen af (filter ‘beoordelingswijze’ = ‘Blind (onafhankelijk)’), daarna de "
         "AI-ondersteunde. Overleg niet over individuele casussen vóór beide pediaters de blinde casussen hebben afgerond.", False),
        ("AI-ondersteunde casussen: " + AI_INSTRUCTION, False),
        (BLIND_INSTRUCTION, False),
    ], n)
    legend(ws, hr, 1)
    hr += 1
    group_row(ws, hr, [(1, 4, "Casus"), (5, 10, "AI-voorstel (enkel bij AI-ondersteund)"),
                       (11, 15, "AI-ondersteunde beoordeling"), (16, 19, "Blinde beoordeling"), (20, 20, "Beide")])
    hr += 1
    header(ws, hr, P1_COLS)
    blind_rows, ai_rows = [], []
    for k, c in enumerate(sorted(cases, key=lambda x: x["test_id"])):
        r = hr + 1 + k
        blind = c["is_blind_shared"]
        vals = [c["test_id"], c["leeftijd_kind"], c["beschrijving_ouder"], BLIND if blind else ASSIST]
        vals += [None] * 6 if blind else proposal_values(c)
        for col, v in enumerate(vals, 1):
            cell = ws.cell(r, col, v)
            cell.alignment, cell.border = WRAP, BORDER
            cell.fill = F_CASE if col <= 4 else (F_NA if blind else F_PROP)
        for col in range(11, 21):
            cell = ws.cell(r, col)
            cell.border, cell.alignment = BORDER, WRAP
            relevant = (16 <= col <= 19) if blind else (11 <= col <= 15)
            cell.fill = F_EDIT if relevant or col == 20 else F_NA
        (blind_rows if blind else ai_rows).append(r)
    L = get_column_letter

    def rng(col, rows):
        return [f"{L(col)}{r}" for r in rows]
    add_list_dv(ws, STATUS, rng(11, ai_rows), "Akkoord / Aangepast / Niet beoordeelbaar. Leeg = niet beoordeeld.")
    add_list_dv(ws, URG, rng(12, ai_rows), "Enkel invullen als u de urgentie wijzigt.")
    add_list_dv(ws, JN, rng(15, ai_rows), "Enkel invullen als u dit wijzigt.")
    add_list_dv(ws, URG, rng(16, blind_rows), "Uw onafhankelijke urgentie.")
    add_list_dv(ws, JN, rng(19, blind_rows), "Volstaat de informatie om de urgentie verantwoord te bepalen?")
    add_prompt_dv(ws, rng(13, ai_rows) + rng(14, ai_rows) + rng(17, blind_rows) + rng(18, blind_rows), SYMPTOM_HELP)
    widths = fit_widths(ws, hr, hr + 1, {1: 11, 2: 12, 3: 60, 4: 16, 5: 14, 6: 30, 7: 30, 8: 14, 9: 34, 10: 40,
                                         11: 16, 12: 16, 13: 22, 14: 22, 15: 16, 16: 16, 17: 22, 18: 22, 19: 16, 20: 30})
    fit_heights(ws, hr + 1, widths)
    ws.freeze_panes = ws.cell(hr + 1, 4)
    ws.auto_filter.ref = f"A{hr}:{L(n)}{ws.max_row}"
    return ws


def simple_case_sheet(wb, title, intro, id_key, cases, cols_after, dvs, with_proposals):
    ws = wb.create_sheet(title)
    cols = [id_key, "leeftijd_kind", "beschrijving_ouder"]
    if with_proposals:
        cols += ["voorstel_urgentie", "voorstel_alarmsymptomen_aanwezig", "voorstel_alarmsymptomen_afwezig",
                 "voorstel_voldoende_informatie", "voorstel_vervolgvraag", "redenering"]
    first_edit = len(cols) + 1
    cols += cols_after
    hr = instruction_block(ws, intro, len(cols))
    if with_proposals:
        legend(ws, hr, 1)
        hr += 1
    header(ws, hr, cols)
    for k, c in enumerate(sorted(cases, key=lambda x: x[id_key])):
        r = hr + 1 + k
        vals = [c[id_key], c["leeftijd_kind"], c["beschrijving_ouder"]] + (proposal_values(c) if with_proposals else [])
        for col, v in enumerate(vals, 1):
            cell = ws.cell(r, col, v)
            cell.alignment, cell.border = WRAP, BORDER
            cell.fill = F_PROP if col > 3 else F_CASE
        for col in range(first_edit, len(cols) + 1):
            cell = ws.cell(r, col)
            cell.fill, cell.border, cell.alignment = F_EDIT, BORDER, WRAP
    last = ws.max_row
    for offset, kind, values, prompt in dvs:
        col = get_column_letter(first_edit + offset)
        ref = [f"{col}{hr + 1}:{col}{last}"]
        if kind == "list":
            add_list_dv(ws, values, ref, prompt)
        else:
            add_prompt_dv(ws, ref, prompt)
    maxw = {1: 11, 2: 12, 3: 60}
    for i in range(4, len(cols) + 1):
        maxw[i] = 40 if cols[i - 1] in ("redenering", "voorstel_vervolgvraag", "opmerking", "opmerking_p2") else 26
    widths = fit_widths(ws, hr, hr + 1, maxw)
    fit_heights(ws, hr + 1, widths)
    ws.freeze_panes = ws.cell(hr + 1, 4)
    ws.auto_filter.ref = f"A{hr}:{get_column_letter(len(cols))}{last}"
    return ws


def new_wb():
    wb = Workbook()
    wb.remove(wb.active)
    wb.properties.creator = "Projectteam pediatrische triage"
    wb.properties.title = "Kandidaat-referentieset pediatrische triage — onderzoeksmateriaal"
    return wb


def main():
    OUT.mkdir(exist_ok=True)
    test = json.load(open(ROOT / "data/test_metadata.json"))["cases"]
    dev = json.load(open(ROOT / "data/dev_metadata.json"))["cases"]

    wb = new_wb()
    cost_sheet(wb)
    guide_sheet(wb)
    p1_sheet(wb, test)
    wb.save(OUT / "triage_pediater_1.xlsx")

    blind = [{k: c[k] for k in ("test_id", "leeftijd_kind", "beschrijving_ouder")} for c in test if c["is_blind_shared"]]
    wb = new_wb()
    guide_sheet(wb)
    simple_case_sheet(
        wb, "Testset_50_Blind",
        [(f"Testset — 50 blinde casussen (handleiding versie {guide.VERSION})", True), (BLIND_INSTRUCTION, False),
         ("Overleg niet over individuele casussen vóór beide pediaters deze 50 casussen hebben afgerond.", False)],
        "test_id", blind,
        ["urgentie_pediater_2", "alarmsymptomen_aanwezig_p2", "alarmsymptomen_afwezig_p2", "voldoende_informatie_p2", "opmerking_p2"],
        [(0, "list", URG, "Uw onafhankelijke urgentie."), (1, "prompt", None, SYMPTOM_HELP), (2, "prompt", None, SYMPTOM_HELP),
         (3, "list", JN, "Volstaat de informatie om de urgentie verantwoord te bepalen?")],
        with_proposals=False)
    wb.save(OUT / "triage_pediater_2.xlsx")

    wb = new_wb()
    simple_case_sheet(
        wb, "Devset_50",
        [(f"Devset — 50 casussen (zelfde handleiding, versie {guide.VERSION}; zie ‘Handleiding_Alarmsymptomen’ in "
          f"triage_pediater_1.xlsx of guidelines/handleiding_v{guide.VERSION}.md)", True), (AI_INSTRUCTION, False),
         ("Eén expliciete ‘Akkoord’ volstaat om een ongewijzigd voorstel te aanvaarden. Leeg = niet beoordeeld.", False)],
        "dev_id", dev,
        ["beoordeling", "correctie_urgentie", "correctie_alarmsymptomen_aanwezig", "correctie_alarmsymptomen_afwezig",
         "correctie_voldoende_informatie", "opmerking"],
        [(0, "list", STATUS, "Akkoord / Aangepast / Niet beoordeelbaar. Leeg = niet beoordeeld."),
         (1, "list", URG, "Enkel invullen als u de urgentie wijzigt."), (2, "prompt", None, SYMPTOM_HELP),
         (3, "prompt", None, SYMPTOM_HELP), (4, "list", JN, "Enkel invullen als u dit wijzigt.")],
        with_proposals=True)
    wb.save(OUT / "dev_pediater.xlsx")
    print("workbooks written")


if __name__ == "__main__":
    main()
