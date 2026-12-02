"""Exact-duplicate and semantic-similarity check within and between splits.

Default: test vs test, dev vs dev, test vs dev  -> data/leakage_candidates.json (flagged pairs to inspect).
Training data: python src/leakage_check.py --candidates data/train/train_vignettes.jsonl --text-field bericht \
                 --id-field train_id --write-clean data/train/train_final.jsonl
  compares every candidate against all test + dev cases (same normalization, model) and writes
  data/leakage_train_check.json. Cosine >= 0.80 only flags for inspection (it mostly measures shared topic).
  A candidate is EXCLUDED from training (eval cases are never touched) if it is an exact duplicate, or
  cosine >= 0.85 together with word-trigram containment >= 0.30, or containment >= 0.50 on its own.
  These two cut-offs were set on 2/12/2026 after inspecting the first 776 training vignettes (max containment 0.42).
"""
import argparse
import json
import re
import unicodedata
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import sentence_transformers
from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
THRESHOLD = 0.80          # flag for manual inspection
REPORT_TOP_K = 15         # also report the most similar pairs below the threshold
EXCL_COSINE, EXCL_TRIGRAM, EXCL_TRIGRAM_ALONE = 0.85, 0.30, 0.50  # training-candidate exclusion rule


def trigrams(text):
    w = normalize(text).split()
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def containment(a, b):
    """Share of the smaller trigram set that also occurs in the other text."""
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def normalize(text):
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"[^\w\s,.]", " ", t)
    t = re.sub(r"[.,]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def load_eval():
    items = []
    for split, key in (("test", "test_id"), ("dev", "dev_id")):
        for c in json.load(open(ROOT / f"data/{split}_metadata.json"))["cases"]:
            items.append({"id": c[key], "split": split, "age": c["leeftijd_kind"], "text": c["beschrijving_ouder"]})
    return items


def settings(model_revision):
    return {"normalization": "NFKC, lowercase, punctuation removed, whitespace collapsed (exact-duplicate check)",
            "embedding_model": MODEL, "embedding_model_revision": model_revision,
            "sentence_transformers": sentence_transformers.__version__,
            "embedding_input": "raw parent message (not normalized)", "similarity": "cosine",
            "threshold": THRESHOLD, "checked_at": datetime.now(timezone.utc).isoformat()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates")
    ap.add_argument("--text-field", default="vignette")
    ap.add_argument("--id-field")
    ap.add_argument("--write-clean", help="write the candidates that are not excluded to this jsonl")
    args = ap.parse_args()
    revision = HfApi().model_info(MODEL).sha
    model = SentenceTransformer(MODEL, revision=revision)
    ev = load_eval()
    ev_emb = model.encode([e["text"] for e in ev], normalize_embeddings=True, convert_to_tensor=True)

    if args.candidates:
        cands = [json.loads(l) for l in open(args.candidates, encoding="utf-8") if l.strip()]
        texts = [c[args.text_field] for c in cands]
        c_emb = model.encode(texts, normalize_embeddings=True, convert_to_tensor=True)
        sims = (c_emb @ ev_emb.T).cpu()
        ev_norm = {normalize(e["text"]): e["id"] for e in ev}
        ev_tri = [trigrams(e["text"]) for e in ev]
        flagged, excluded = [], []
        for i, t in enumerate(texts):
            j = int(sims[i].argmax())
            s = float(sims[i, j])
            exact = ev_norm.get(normalize(t))
            tri = trigrams(t)
            k, ctn = max(((k, containment(tri, e)) for k, e in enumerate(ev_tri)), key=lambda x: x[1])
            excl = bool(exact) or (s >= EXCL_COSINE and containment(tri, ev_tri[j]) >= EXCL_TRIGRAM) or ctn >= EXCL_TRIGRAM_ALONE
            if exact or s >= THRESHOLD or excl:
                cid = cands[i].get(args.id_field) if args.id_field else i
                flagged.append({"candidate_id": cid, "nearest_eval_id": ev[j]["id"], "cosine": round(s, 4),
                                "trigram_containment_with_nearest": round(containment(tri, ev_tri[j]), 4),
                                "max_trigram_containment": round(ctn, 4), "max_trigram_eval_id": ev[k]["id"],
                                "exact_duplicate_of": exact, "excluded_from_training": excl,
                                "candidate_text": t, "eval_text": ev[j]["text"]})
            if excl:
                excluded.append(i)
        cfg = settings(revision)
        cfg["training_exclusion_rule"] = {"cosine": EXCL_COSINE, "trigram_containment_with_cosine": EXCL_TRIGRAM,
                                          "trigram_containment_alone": EXCL_TRIGRAM_ALONE, "exact_duplicate": True}
        json.dump({"settings": cfg, "candidates_file": args.candidates, "n_candidates": len(cands),
                   "n_flagged": len(flagged), "n_excluded": len(excluded), "flagged": flagged},
                  open(ROOT / "data/leakage_train_check.json", "w"), ensure_ascii=False, indent=1)
        if args.write_clean:
            with open(args.write_clean, "w", encoding="utf-8") as f:
                f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for i, c in enumerate(cands) if i not in set(excluded))
        print(f"{len(flagged)} flagged, {len(excluded)} excluded of {len(cands)}")
        return

    sims = (ev_emb @ ev_emb.T).cpu()
    norm = [normalize(e["text"]) for e in ev]
    pairs = []
    for i, j in combinations(range(len(ev)), 2):
        pairs.append({"a": ev[i]["id"], "b": ev[j]["id"], "scope": f"{ev[i]['split']}-{ev[j]['split']}",
                      "cosine": round(float(sims[i, j]), 4), "exact_duplicate": norm[i] == norm[j],
                      "age_a": ev[i]["age"], "age_b": ev[j]["age"], "text_a": ev[i]["text"], "text_b": ev[j]["text"]})
    pairs.sort(key=lambda p: -p["cosine"])
    flagged = [p for p in pairs if p["exact_duplicate"] or p["cosine"] >= THRESHOLD]
    top_cross = [p for p in pairs if p["scope"] in ("test-dev", "dev-test")][:REPORT_TOP_K]
    out = {"settings": settings(revision), "n_cases": len(ev), "n_pairs": len(pairs),
           "n_exact_duplicates": sum(p["exact_duplicate"] for p in pairs), "flagged": flagged,
           "top_pairs_overall": pairs[:REPORT_TOP_K], "top_pairs_cross_split": top_cross}
    json.dump(out, open(ROOT / "data/leakage_candidates.json", "w"), ensure_ascii=False, indent=1)
    print(f"exact={out['n_exact_duplicates']} flagged={len(flagged)}")
    for p in pairs[:REPORT_TOP_K]:
        print(p["a"], p["b"], p["scope"], p["cosine"])


if __name__ == "__main__":
    main()
