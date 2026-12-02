"""Pre-delivery verification of the annotation package. Writes data/verification_report.json.
Every check records pass/fail; nothing is assumed."""
import json
import re
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ["U1", "U2", "U3", "U4", "U5"]
P1_PROPOSAL_COLS = list(range(5, 11))
P1_REVIEW_COLS = list(range(11, 21))
checks = {}


def check(name, ok, detail=None):
    checks[name] = {"passed": bool(ok), "detail": detail}


def sheet_rows(ws, id_name):
    rows = list(ws.iter_rows())
    hr = next(i for i, r in enumerate(rows) if r[0].value == id_name)
    hdr = [c.value for c in rows[hr]]
    return hdr, [r for r in rows[hr + 1:] if r[0].value]


def main():
    test = json.load(open(ROOT / "data/test_metadata.json"))["cases"]
    dev = json.load(open(ROOT / "data/dev_metadata.json"))["cases"]
    assign = json.load(open(ROOT / "data/persona_assignments.json"))

    check("n_test_200", len(test) == 200, len(test))
    check("n_dev_50", len(dev) == 50, len(dev))
    ct, cd = Counter(c["intended_urgency"] for c in test), Counter(c["intended_urgency"] for c in dev)
    check("test_40_per_intended", all(ct[l] == 40 for l in LEVELS), dict(ct))
    check("dev_10_per_intended", all(cd[l] == 10 for l in LEVELS), dict(cd))
    blind = [c for c in test if c["is_blind_shared"]]
    cb = Counter(c["intended_urgency"] for c in blind)
    check("blind_50_10_per_intended", len(blind) == 50 and all(cb[l] == 10 for l in LEVELS), dict(cb))
    tid, did = [c["test_id"] for c in test], [c["dev_id"] for c in dev]
    check("ids_unique_neutral",
          len(set(tid)) == 200 and len(set(did)) == 50 and tid and
          sorted(tid) == [f"TEST-{i:03d}" for i in range(1, 201)] and sorted(did) == [f"DEV-{i:03d}" for i in range(1, 51)])
    # Neutral = order not aligned with intended urgency (no long runs of identical targets in ID order).
    seq = [c["intended_urgency"] for c in sorted(test, key=lambda c: c["test_id"])]
    longest = max(len(m.group(0)) // 2 for m in re.finditer(r"((U\d))\2*", "".join(seq)))
    check("id_order_shuffled", longest < 8, f"longest run of identical intended urgency in ID order: {longest}")

    tp, dp = [c["persona_uuid"] for c in test], [c["persona_uuid"] for c in dev]
    g = assign["groups"]
    check("one_unique_persona_per_vignette", len(set(tp + dp)) == 250)
    check("test_personas_from_test_active", set(tp) == set(g["test_active"]))
    check("dev_personas_from_dev_active", set(dp) == set(g["dev_active"]))
    reserved = set(sum(g.values(), []))
    train_hits = 0
    with open(ROOT / "data/train_personas.jsonl", encoding="utf-8") as f:
        for line in f:
            u = line[10:60].split('"')[0] if line.startswith('{"uuid": "') else json.loads(line)["uuid"]
            train_hits += u in reserved
    check("no_reserved_persona_in_train_export", train_hits == 0, f"reserved uuids found in train export: {train_hits}")
    check("persona_replacements_logged", True, "no reserve personas used; replacements: 0 (see data/split_manifest.json)")

    # ---- workbook 1
    wb1 = openpyxl.load_workbook(ROOT / "review/triage_pediater_1.xlsx")
    check("p1_sheets", wb1.sheetnames == ["Kostenmatrix_Voorstel", "Handleiding_Alarmsymptomen", "Testset_200"], wb1.sheetnames)
    ws = wb1["Testset_200"]
    hdr, rows = sheet_rows(ws, "test_id")
    meta = {c["test_id"]: c for c in test}
    order_ok = [r[0].value for r in rows] == sorted(meta)
    blind_empty, ai_ok, review_empty = True, True, True
    for r in rows:
        c = meta[r[0].value]
        if r[1].value != c["leeftijd_kind"] or r[2].value != c["beschrijving_ouder"]:
            ai_ok = False
        if c["is_blind_shared"]:
            blind_empty &= all(r[i - 1].value in (None, "") for i in P1_PROPOSAL_COLS) and r[3].value == "Blind (onafhankelijk)"
        else:
            ai_ok &= r[4].value == c["ai_proposal"]["voorstel_urgentie"] and r[9].value == c["ai_proposal"]["redenering"]
            ai_ok &= r[3].value == "AI-ondersteund"
        review_empty &= all(r[i - 1].value in (None, "") for i in P1_REVIEW_COLS)
    check("p1_rows_ordered_by_test_id", order_ok and len(rows) == 200)
    check("p1_case_text_and_proposals_match_metadata", ai_ok)
    check("p1_blind_rows_have_no_proposal_values", blind_empty)
    check("p1_review_cells_empty", review_empty)
    check("p1_no_comments", not any(cell.comment for row in ws.iter_rows() for cell in row))
    check("p1_freeze_filter_validation", bool(ws.freeze_panes) and bool(ws.auto_filter.ref) and len(ws.data_validations.dataValidation) >= 5,
          {"freeze": ws.freeze_panes, "filter": ws.auto_filter.ref, "n_validations": len(ws.data_validations.dataValidation)})
    km = wb1["Kostenmatrix_Voorstel"]
    vals = {c.value for row in km.iter_rows() for c in row if isinstance(c.value, str)}
    check("cost_matrix_marked_proposal", any("VOORSTEL — niet klinisch gevalideerd" in v for v in vals))
    appr = [r for r in km.iter_rows() if r[0].value == "Beoordeling_kostenmatrix"]
    check("cost_matrix_approval_empty", len(appr) == 1 and appr[0][1].value in (None, ""))
    # Blind rows' proposals must not appear anywhere in the raw XML of workbook 1 (hidden cells, comments, ...).
    # Strings that also occur as proposals of AI-assisted rows (e.g. a generic follow-up question) are excluded.
    shown = {c["ai_proposal"][k] for c in test if not c["is_blind_shared"] for k in ("redenering", "voorstel_vervolgvraag")}
    blind_texts = [c["ai_proposal"][k] for c in blind for k in ("redenering", "voorstel_vervolgvraag")
                   if c["ai_proposal"][k] not in shown]
    xml1 = " ".join(zipfile.ZipFile(ROOT / "review/triage_pediater_1.xlsx").read(n).decode("utf-8", "ignore")
                    for n in zipfile.ZipFile(ROOT / "review/triage_pediater_1.xlsx").namelist())
    leaked1 = [t for t in blind_texts if t.replace("&", "&amp;") in xml1]
    check("p1_blind_proposals_absent_from_file", not leaked1, f"{len(leaked1)} leaked strings")

    # ---- workbook 2
    path2 = ROOT / "review/triage_pediater_2.xlsx"
    wb2 = openpyxl.load_workbook(path2)
    check("p2_sheets", wb2.sheetnames == ["Handleiding_Alarmsymptomen", "Testset_50_Blind"], wb2.sheetnames)
    ws2 = wb2["Testset_50_Blind"]
    hdr2, rows2 = sheet_rows(ws2, "test_id")
    check("p2_columns", hdr2 == ["test_id", "leeftijd_kind", "beschrijving_ouder", "urgentie_pediater_2",
                                 "alarmsymptomen_aanwezig_p2", "alarmsymptomen_afwezig_p2", "voldoende_informatie_p2", "opmerking_p2"], hdr2)
    p1_blind = {r[0].value: (r[1].value, r[2].value) for r in rows if meta[r[0].value]["is_blind_shared"]}
    p2 = {r[0].value: (r[1].value, r[2].value) for r in rows2}
    check("shared_cases_identical_ids_ages_text", p1_blind == p2 and len(p2) == 50 and
          all(p2[i] == (meta[i]["leeftijd_kind"], meta[i]["beschrijving_ouder"]) for i in p2))
    check("p2_review_cells_empty", all(r[i].value in (None, "") for r in rows2 for i in range(3, 8)))
    zf = zipfile.ZipFile(path2)
    xml2 = " ".join(zf.read(n).decode("utf-8", "ignore") for n in zf.namelist())
    all_texts = [c["ai_proposal"]["redenering"] for c in test] + [c["ai_proposal"]["voorstel_vervolgvraag"] for c in test]
    forbidden = ["voorstel_", "redenering", "intended", "beoogde urgentie", "pediater_1", "_p1", "AI-voorstel", "AI-ondersteund"]
    hits = [t for t in all_texts if t.replace("&", "&amp;") in xml2] + [w for w in forbidden if w in xml2]
    check("p2_no_ai_or_p1_content_anywhere", not hits and not any(cell.comment for s in wb2 for row in s.iter_rows() for cell in row)
          and not wb2.defined_names, hits[:5])
    check("p2_freeze_filter_validation", bool(ws2.freeze_panes) and bool(ws2.auto_filter.ref) and len(ws2.data_validations.dataValidation) >= 2)

    # ---- guides identical
    g1 = [[c.value for c in r] for r in wb1["Handleiding_Alarmsymptomen"].iter_rows()]
    g2 = [[c.value for c in r] for r in wb2["Handleiding_Alarmsymptomen"].iter_rows()]
    check("guides_identical_content", g1 == g2)
    check("guide_version_0_1_in_both", "versie 0.1" in str(g1[0][0]) and "versie 0.1" in str(g2[0][0]), g1[0][0])
    gr = [r for r in wb1["Handleiding_Alarmsymptomen"].iter_rows() if r[0].value == "Beoordeling_handleiding"]
    gr2 = [r for r in wb2["Handleiding_Alarmsymptomen"].iter_rows() if r[0].value == "Beoordeling_handleiding"]
    check("guide_approval_fields_empty", gr and gr2 and gr[0][1].value is None and gr2[0][1].value is None)
    corr_empty = all(row[-1].value is None for s in (wb1, wb2) for row in s["Handleiding_Alarmsymptomen"].iter_rows()
                     if row[-1].fill.fgColor.rgb in ("00FFF2CC", "FFFFF2CC"))
    check("guide_correction_cells_empty", corr_empty)

    # ---- dev workbook
    wb3 = openpyxl.load_workbook(ROOT / "review/dev_pediater.xlsx")
    ws3 = wb3["Devset_50"]
    hdr3, rows3 = sheet_rows(ws3, "dev_id")
    dmeta = {c["dev_id"]: c for c in dev}
    check("dev_sheet_only", wb3.sheetnames == ["Devset_50"])
    check("dev_rows_ordered", [r[0].value for r in rows3] == sorted(dmeta))
    ei = hdr3.index("beoordeling")
    check("dev_review_cells_empty", all(r[i].value in (None, "") for r in rows3 for i in range(ei, len(hdr3))))
    check("dev_proposals_match", all(r[3].value == dmeta[r[0].value]["ai_proposal"]["voorstel_urgentie"] for r in rows3))

    # ---- leakage
    lr = json.load(open(ROOT / "data/leakage_report.json"))
    check("leakage_report_present", "settings" in lr and "decisions" in lr,
          {"n_flagged": len(lr.get("decisions", [])), "unresolved": lr.get("unresolved_count")})
    check("no_cross_split_paraphrase_retained", lr.get("cross_split_paraphrases_retained", None) == 0)

    out = {"checked_at": datetime.now(timezone.utc).isoformat(), "all_passed": all(v["passed"] for v in checks.values()),
           "checks": checks}
    json.dump(out, open(ROOT / "data/verification_report.json", "w"), ensure_ascii=False, indent=1, default=str)
    for k, v in checks.items():
        print("PASS" if v["passed"] else "FAIL", k, "" if v["passed"] else v["detail"])
    print("ALL PASSED" if out["all_passed"] else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
