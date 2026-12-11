"""Process completed pediatrician workbooks into reviewed labels and (for the blind subset) agreement.

Usage:
  python src/process_reviews.py --p1 review/ingevuld/triage_pediater_1.xlsx \
      --p2 review/ingevuld/triage_pediater_2.xlsx --dev review/ingevuld/dev_pediater.xlsx
  python src/process_reviews.py --p1 review/ingevuld/triage_pediater_1.xlsx --costs-only   # cost matrix only
  python src/process_reviews.py --p1 review/ingevuld/triage_pediater_1.xlsx   # before p2: blind-50 stays open

Rules (see README):
- A blank review status is never approval; the row is reported as `niet_beoordeeld`.
- AI-assisted `Akkoord`: the AI proposal becomes the clinician-reviewed label.
- `Aangepast`: explicit corrections overwrite the matching proposal field; empty correction = unchanged;
  `Geen` = empty symptom list. `Aangepast` without any correction is flagged for clarification.
- `Niet beoordeelbaar` is flagged; no label is assigned.
- `Niet betrouwbaar te bepalen` is kept as its own outcome, never mapped onto U1-U5.
- Blind rows keep both independent ratings untouched; the reference label for a blind case stays
  open until consensus/adjudication is recorded in data/adjudication.json (separate fields).
- Agreement is computed over the blind rows with an urgency from both pediatricians; missing rows are listed
  (complete = False), never imputed.
- Cost matrix (sheet Kostenmatrix_Voorstel, workbook p1): written to data/reviewed/cost_matrix.json only when
  `Akkoord` with unchanged values or `Aanpassen` with changed values, all numbers >= 0 and a zero diagonal.
  Anything else is flagged and no matrix is written (GRPO then keeps waiting; see reward.py).
Outputs: data/reviewed/test_reviewed.json, dev_reviewed.json, review_flags.json, agreement_blind50.json,
cost_matrix.json (+ cost_matrix_flags.json)
"""
import argparse
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
LEVELS = ["U1", "U2", "U3", "U4", "U5"]
NBB = "Niet betrouwbaar te bepalen"
CODE_RE = re.compile(r"\bA\d{2}\b")

from build_workbooks import COSTS  # noqa: E402  the proposal shown in the cost-matrix sheet


def read_sheet(path, sheet):
    ws = openpyxl.load_workbook(path, data_only=True)[sheet]
    rows = list(ws.iter_rows(values_only=True))
    hdr_idx = next(i for i, r in enumerate(rows) if r and r[0] in ("test_id", "dev_id"))
    hdr = [str(h) if h is not None else "" for h in rows[hdr_idx]]
    out = []
    for r in rows[hdr_idx + 1:]:
        if r and r[0]:
            out.append({h: (str(v).strip() if v is not None and str(v).strip() else None) for h, v in zip(hdr, r)})
    return out


def parse_codes(cell):
    """None -> None (not filled); 'Geen' -> []; otherwise the list of A-codes (+ free text kept)."""
    if cell is None:
        return None
    if cell.strip().lower() == "geen":
        return []
    codes = sorted(set(CODE_RE.findall(cell)))
    return codes if codes else {"vrije_tekst": cell}


def proposal(meta):
    p = meta["ai_proposal"]
    return {"urgentie": p["voorstel_urgentie"],
            "alarmsymptomen_aanwezig": [c["code"] for c in p["voorstel_alarmsymptomen_aanwezig"]],
            "alarmsymptomen_afwezig": [c["code"] for c in p["voorstel_alarmsymptomen_afwezig"]],
            "voldoende_informatie": p["voorstel_voldoende_informatie"]}


def assisted_row(row, meta, sfx, status_col, flags, case_id):
    status = row.get(status_col)
    rec = {"beoordelingswijze": "AI-ondersteund", "ai_proposal_original": meta["ai_proposal"],
           "review_status": status, "corrections": {}, "reviewed_label": None}
    corr = {"urgentie": row.get(f"correctie_urgentie{sfx}"),
            "alarmsymptomen_aanwezig": parse_codes(row.get(f"correctie_alarmsymptomen_aanwezig{sfx}")),
            "alarmsymptomen_afwezig": parse_codes(row.get(f"correctie_alarmsymptomen_afwezig{sfx}")),
            "voldoende_informatie": row.get(f"correctie_voldoende_informatie{sfx}")}
    corr = {k: v for k, v in corr.items() if v is not None}
    rec["corrections"] = corr
    rec["opmerking"] = row.get(f"opmerking{sfx}")
    if status is None:
        flags.append({"id": case_id, "flag": "niet_beoordeeld"})
        if corr:
            flags.append({"id": case_id, "flag": "correcties_zonder_status"})
    elif status == "Akkoord":
        if corr:
            flags.append({"id": case_id, "flag": "akkoord_met_correcties_verduidelijken"})
        else:
            rec["reviewed_label"] = proposal(meta)
    elif status == "Aangepast":
        if not corr:
            flags.append({"id": case_id, "flag": "aangepast_zonder_correctie"})
        else:
            label = proposal(meta)
            label.update(corr)
            rec["reviewed_label"] = label
    elif status == "Niet beoordeelbaar":
        flags.append({"id": case_id, "flag": "niet_beoordeelbaar"})
    else:
        flags.append({"id": case_id, "flag": f"onbekende_status:{status}"})
    return rec


def blind_rating(row, sfx_urg, sfx):
    return {"urgentie": row.get(sfx_urg),
            "alarmsymptomen_aanwezig": parse_codes(row.get(f"alarmsymptomen_aanwezig{sfx}")),
            "alarmsymptomen_afwezig": parse_codes(row.get(f"alarmsymptomen_afwezig{sfx}")),
            "voldoende_informatie": row.get(f"voldoende_informatie{sfx}"),
            "opmerking": row.get(f"opmerking{sfx}")}


def linear_weighted_kappa(a, b, cats):
    k = len(cats)
    idx = {c: i for i, c in enumerate(cats)}
    n = len(a)
    obs = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1
    ra = [sum(obs[i]) for i in range(k)]
    cb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    w = lambda i, j: abs(i - j) / (k - 1)
    do = sum(w(i, j) * obs[i][j] for i in range(k) for j in range(k)) / n
    de = sum(w(i, j) * ra[i] * cb[j] for i in range(k) for j in range(k)) / (n * n)
    return 1 - do / de if de else None


def cohen_kappa_binary(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else None


def kappa_ci(graded, n_boot=2000, seed=0, alpha=0.05):
    """Percentile bootstrap CI over cases for the linear weighted kappa."""
    rng = random.Random(seed)
    ks = []
    for _ in range(n_boot):
        s = [graded[rng.randrange(len(graded))] for _ in graded]
        k = linear_weighted_kappa([x for x, _ in s], [y for _, y in s], LEVELS)
        if k is not None:
            ks.append(k)
    ks.sort()
    return [ks[int(alpha / 2 * len(ks))], ks[int((1 - alpha / 2) * len(ks)) - 1]]


def agreement(blind):
    """Agreement over the blind cases that have an urgency from both pediatricians.
    If some are missing, the result says so (complete = False) and lists them; they are never imputed."""
    missing = [c for c, r in blind.items() if r["p1"]["urgentie"] is None or r["p2"]["urgentie"] is None]
    blind = {c: r for c, r in blind.items() if c not in missing}
    if not blind:
        return {"computed": False, "reason": "geen casussen met beide onafhankelijke beoordelingen", "missing_ids": missing}
    both = [(r["p1"]["urgentie"], r["p2"]["urgentie"]) for r in blind.values()]
    graded = [(x, y) for x, y in both if x in LEVELS and y in LEVELS]
    res = {"computed": True, "complete": not missing, "n_double_rated": len(both), "missing_ids": missing,
           "n_in_kappa": len(graded),
           "unresolved_outcomes": {"p1_" + NBB: sum(x == NBB for x, _ in both),
                                   "p2_" + NBB: sum(y == NBB for _, y in both),
                                   "pairs_excluded_from_kappa": len(both) - len(graded)},
           "raw_agreement_urgency_all_outcomes": sum(x == y for x, y in both) / len(both)}
    if graded:
        res["raw_agreement_urgency_in_kappa"] = sum(x == y for x, y in graded) / len(graded)
        res["linear_weighted_kappa_urgency"] = linear_weighted_kappa([x for x, _ in graded], [y for _, y in graded], LEVELS)
        res["linear_weighted_kappa_urgency_ci95"] = kappa_ci(graded)
        res["exact_or_adjacent_agreement_in_kappa"] = sum(abs(LEVELS.index(x) - LEVELS.index(y)) <= 1 for x, y in graded) / len(graded)
    # Symptom agreement: per code, present yes/no, over cases where both entered a code list.
    sym_rows = [(r["p1"]["alarmsymptomen_aanwezig"], r["p2"]["alarmsymptomen_aanwezig"]) for r in blind.values()]
    sym_rows = [(set(x), set(y)) for x, y in sym_rows if isinstance(x, list) and isinstance(y, list)]
    codes = sorted(set().union(*[x | y for x, y in sym_rows])) if sym_rows else []
    res["symptoms_present"] = {
        "n_cases_with_both_lists": len(sym_rows),
        "mean_jaccard": (sum((len(x & y) / len(x | y)) if (x | y) else 1.0 for x, y in sym_rows) / len(sym_rows)) if sym_rows else None,
        "per_code_kappa": {c: cohen_kappa_binary([c in x for x, _ in sym_rows], [c in y for _, y in sym_rows]) for c in codes},
    }
    return res


def read_cost_matrix(path):
    """Read the cost-matrix sheet of the p1 workbook. Returns (record or None if not approved, flags)."""
    rows = list(openpyxl.load_workbook(path, data_only=True)["Kostenmatrix_Voorstel"].iter_rows(values_only=True))
    first = lambda label: next(i for i, r in enumerate(rows) if r and r[0] == label)  # noqa: E731
    top = first("Referentie ↓ / Voorspeld →") + 1
    status_row = first("Beoordeling_kostenmatrix")
    status = rows[status_row][1]
    remark = rows[status_row + 1][1] if status_row + 1 < len(rows) else None
    flags, costs = [], []
    for i in range(5):
        row = []
        for j in range(5):
            v = rows[top + i][j + 1]
            try:
                v = float(str(v).replace(",", "."))
            except ValueError:
                flags.append({"id": f"U{i + 1}->U{j + 1}", "flag": f"kostenmatrix_geen_getal:{v}"})
                v = None
            if v is not None and v < 0:
                flags.append({"id": f"U{i + 1}->U{j + 1}", "flag": "kostenmatrix_negatief"})
            row.append(int(v) if v is not None and v == int(v) else v)
        costs.append(row)
    if any(costs[i][i] not in (0, None) for i in range(5)):
        flags.append({"id": "diagonaal", "flag": "kostenmatrix_diagonaal_niet_nul"})
    changed = [f"U{i + 1}->U{j + 1}: {COSTS[i][j]} -> {costs[i][j]}" for i in range(5) for j in range(5)
               if costs[i][j] != COSTS[i][j]]
    if status is None:
        flags.append({"id": "kostenmatrix", "flag": "kostenmatrix_niet_beoordeeld"})
    elif status == "Akkoord" and changed:
        flags.append({"id": "kostenmatrix", "flag": "kostenmatrix_akkoord_met_wijzigingen_verduidelijken"})
    elif status == "Aanpassen" and not changed:
        flags.append({"id": "kostenmatrix", "flag": "kostenmatrix_aanpassen_zonder_wijziging"})
    elif status not in ("Akkoord", "Aanpassen"):
        flags.append({"id": "kostenmatrix", "flag": f"kostenmatrix_onbekende_status:{status}"})
    if flags:
        return None, flags
    return {"costs": costs, "status": status, "changed_from_proposal": changed, "opmerking": remark,
            "source": str(Path(path).resolve().relative_to(ROOT)) if Path(path).resolve().is_relative_to(ROOT) else str(path),
            "processed_at": datetime.now(timezone.utc).isoformat()}, []


def write_cost_matrix(path, out):
    rec, flags = read_cost_matrix(path)
    if rec:
        json.dump(rec, open(out / "cost_matrix.json", "w"), ensure_ascii=False, indent=1)
    json.dump(flags, open(out / "cost_matrix_flags.json", "w"), ensure_ascii=False, indent=1)
    print(f"cost matrix: {'approved (' + rec['status'] + ') -> ' + str(out / 'cost_matrix.json') if rec else 'NOT approved'}"
          f"; {len(flags)} flags")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1", required=True)
    ap.add_argument("--p2")
    ap.add_argument("--dev")
    ap.add_argument("--costs-only", action="store_true", help="only process the cost matrix (p1 workbook)")
    args = ap.parse_args()
    out = ROOT / "data/reviewed"
    out.mkdir(exist_ok=True)
    write_cost_matrix(args.p1, out)
    if args.costs_only:
        return
    if not args.p2:
        print("No --p2: the blind-50 keep only rating p1 and get no reference label; agreement is not computed.")
    test_meta = {m["test_id"]: m for m in json.load(open(ROOT / "data/test_metadata.json"))["cases"]}
    flags, test_out, blind = [], {}, {}
    p1 = {r["test_id"]: r for r in read_sheet(args.p1, "Testset_200")}
    p2 = {r["test_id"]: r for r in read_sheet(args.p2, "Testset_50_Blind")} if args.p2 else {}
    for cid, meta in test_meta.items():
        row = p1.get(cid)
        if row is None:
            flags.append({"id": cid, "flag": "ontbreekt_in_werkboek_p1"})
            continue
        if meta["is_blind_shared"]:
            r1 = blind_rating(row, "urgentie_pediater_1", "_p1")
            r2 = blind_rating(p2.get(cid, {}), "urgentie_pediater_2", "_p2")
            for who, r in (("p1", r1), ("p2", r2)):
                if r["urgentie"] is None:
                    flags.append({"id": cid, "flag": f"blind_{who}_urgentie_leeg"})
            if row.get("beoordeling_p1") or row.get("correctie_urgentie_p1"):
                flags.append({"id": cid, "flag": "blind_rij_bevat_ai_workflow_invoer"})
            blind[cid] = {"p1": r1, "p2": r2}
            test_out[cid] = {"beoordelingswijze": "Blind (onafhankelijk)", "ai_proposal_original": meta["ai_proposal"],
                             "independent": {"p1": r1, "p2": r2}, "adjudicated_label": None}
        else:
            if row.get("urgentie_pediater_1"):
                flags.append({"id": cid, "flag": "ai_rij_bevat_blinde_invoer"})
            test_out[cid] = assisted_row(row, meta, "_p1", "beoordeling_p1", flags, cid)
    adj_path = ROOT / "data/adjudication.json"
    if adj_path.exists():
        for cid, a in json.load(open(adj_path)).items():
            test_out[cid]["adjudicated_label"] = a  # kept separate from the independent ratings
    json.dump(test_out, open(out / "test_reviewed.json", "w"), ensure_ascii=False, indent=1)
    if args.dev:
        dev_meta = {m["dev_id"]: m for m in json.load(open(ROOT / "data/dev_metadata.json"))["cases"]}
        dev_rows = {r["dev_id"]: r for r in read_sheet(args.dev, "Devset_50")}
        dev_out = {cid: assisted_row(dev_rows.get(cid, {}), m, "", "beoordeling", flags, cid) for cid, m in dev_meta.items()}
        json.dump(dev_out, open(out / "dev_reviewed.json", "w"), ensure_ascii=False, indent=1)
    json.dump(flags, open(out / "review_flags.json", "w"), ensure_ascii=False, indent=1)
    json.dump(agreement(blind), open(out / "agreement_blind50.json", "w"), indent=1)
    print(f"{len(flags)} flags; agreement computed: {agreement(blind)['computed']}")


if __name__ == "__main__":
    main()
