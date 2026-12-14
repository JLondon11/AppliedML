"""Application: UAV Operational Knowledge Systems, NASA ASRS UAS encounter reports.

Data: 50 ASRS-curated UAS/drone encounter reports (Nov 2024 - Mar 2025), each with a
free-text narrative and synopsis plus ASRS analyst coding (anomaly, result, contributing
factors, flight phase). Coding is done by NASA ASRS analysts and is independent of every
system evaluated here.

Experiment 1 (retrieval, Application section): ten analyst information needs written in
natural language; a report is relevant iff its ASRS coding contains the mapped code.
Systems: random ranking (expected), TF-IDF, BM25, frozen MiniLM (all-MiniLM-L6-v2) dense
retrieval, BM25+MiniLM reciprocal-rank fusion over narrative+synopsis text.
Metrics per query: AP, P@5, nDCG@10; mean with bootstrap CI over queries.

Experiment 2 (nested case study): detect near-mid-air-collision (ASRS anomaly
"Conflict NMAC", 23/50) from the narrative alone, leave-one-report-out, TF-IDF+LR and
MiniLM+LR, versus a keyword rule. Metrics: ROC AUC with bootstrap CI, accuracy.
Scope: 50 reports is a small sample; results characterize this curated set only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, SEED, average_precision, bootstrap_ci, environment, ndcg_at_k, seed_everything, write_json  # noqa: E402
from retrieval_common import tokenize  # noqa: E402

HERE = Path(__file__).resolve().parent
MINILM, MINILM_REV = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
QUERIES = [
    ("near mid-air collision between a drone and a manned aircraft", "events__anomaly", "Conflict NMAC"),
    ("airborne conflict with another aircraft that was not a near miss", "events__anomaly", "Conflict Airborne Conflict"),
    ("pilot took evasive action to avoid the drone", "events__result", "Flight Crew Took Evasive Action"),
    ("aircraft was damaged in the event", "events__result", "Aircraft Aircraft Damaged"),
    ("loss of control or lost link with the unmanned aircraft", "events__anomaly|events__result", "Loss Of Aircraft Control|Lost Link"),
    ("equipment malfunction or aircraft equipment problem", "events__anomaly", "Aircraft Equipment Problem"),
    ("software or automation contributed to the event", "assessments__contributing_factors_situations", "Software and Automation"),
    ("weather conditions contributed to the event", "assessments__contributing_factors_situations", "Weather"),
    ("drone encountered while the aircraft was on final approach to land", "ac1__flight_phase", "Final Approach"),
    ("crew asked air traffic control for help or clarification", "events__result", "Flight Crew Requested ATC Assistance"),
]


def relevant(df, fields, codes):
    m = np.zeros(len(df), dtype=bool)
    for f in fields.split("|"):
        for c in codes.split("|"):
            m |= df[f].fillna("").str.contains(c, regex=False).values
    return m


def main():
    seed_everything()
    df = pd.read_csv(DATA / "asrs_uas/data/asrs_uas_reports_clean.csv")
    df["doc"] = (df.report1__synopsis.fillna("") + " " + df.report1__narrative.fillna("") + " " + df.report2__narrative.fillna("")).str.strip()
    ids = df.acn.astype(str).tolist()
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(MINILM, revision=MINILM_REV, device="cpu")
    D = enc.encode(df.doc.tolist(), normalize_embeddings=True)
    tf = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, sublinear_tf=True, lowercase=False)
    T = tf.fit_transform(df.doc)
    bm = BM25Okapi([tokenize(t) for t in df.doc])

    def rrf(*scores, k=60):
        tot = 0
        for s in scores:
            r = np.empty(len(s)); r[np.argsort(-s)] = np.arange(1, len(s) + 1)
            tot = tot + 1 / (k + r)
        return tot

    rows = []
    for qtext, field, code in QUERIES:
        rel = relevant(df, field, code)
        relset = {ids[i] for i in np.where(rel)[0]}
        s_tf = (T @ tf.transform([qtext]).T).toarray().ravel()
        s_bm = np.asarray(bm.get_scores(tokenize(qtext)))
        s_mn = D @ enc.encode([qtext], normalize_embeddings=True)[0]
        systems = {"TF-IDF": s_tf, "BM25": s_bm, "MiniLM dense": s_mn, "BM25 + MiniLM (RRF)": rrf(s_bm, s_mn)}
        for name, s in systems.items():
            ranked = [ids[i] for i in np.argsort(-s, kind="stable")]
            rows.append({"query": qtext, "asrs_code": code, "n_relevant": int(rel.sum()), "method": name,
                         "AP": average_precision(ranked, relset), "P@5": len(set(ranked[:5]) & relset) / 5,
                         "nDCG@10": ndcg_at_k(ranked, {d: 1 for d in relset}, 10)})
        rows.append({"query": qtext, "asrs_code": code, "n_relevant": int(rel.sum()), "method": "Random (expected)",
                     "AP": rel.mean(), "P@5": rel.mean(), "nDCG@10": np.nan})
    R = pd.DataFrame(rows)
    retrieval = {m: {k: {"mean": float(g[k].mean()), "ci95": bootstrap_ci(g[k].dropna().values)} for k in ("AP", "P@5")}
                 for m, g in R.groupby("method")}
    for m, v in retrieval.items():
        print(m, round(v["AP"]["mean"], 3), round(v["P@5"]["mean"], 3))

    # Experiment 2: NMAC detection from narrative, leave-one-out
    y = relevant(df, "events__anomaly", "Conflict NMAC").astype(int)
    narr = (df.report1__narrative.fillna("") + " " + df.report2__narrative.fillna("")).values
    En = enc.encode(list(narr), normalize_embeddings=True)
    p_tf, p_mn = np.zeros(len(y)), np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        Xtr = v.fit_transform(narr[tr])
        p_tf[i] = LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced").fit(Xtr, y[tr]).predict_proba(v.transform([narr[i]]))[0, 1]
        p_mn[i] = LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced").fit(En[tr], y[tr]).predict_proba(En[i:i + 1])[0, 1]
    rule = pd.Series(narr).str.contains(r"\b(?:NMAC|near miss|near mid|close call|feet (?:below|above|from)|passed within)", case=False, regex=True).astype(float).values
    det = {}
    for name, p in (("TF-IDF + LR", p_tf), ("MiniLM + LR", p_mn), ("Keyword rule", rule)):
        det[name] = {"auc": roc_auc_score(y, p), "auc_ci95": bootstrap_ci(lambda i: roc_auc_score(y[i], p[i]) if len(set(y[i])) > 1 else 0.5, n=len(y)),
                     "accuracy@0.5": float(((p >= 0.5) == y).mean())}
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in det[name].items()})
    (HERE / "results").mkdir(exist_ok=True)
    R.to_csv(HERE / "results/retrieval_per_query.csv", index=False)
    pd.DataFrame({"acn": ids, "nmac": y, "TF-IDF + LR": p_tf, "MiniLM + LR": p_mn, "Keyword rule": rule}).to_csv(HERE / "results/nmac_loo_predictions.csv", index=False)
    write_json(HERE / "results/metrics.json", {
        "dataset": "NASA ASRS curated UAS encounter reports (n=50, 2024-11 to 2025-03)",
        "queries": [{"text": q, "field": f, "code": c} for q, f, c in QUERIES],
        "retrieval": retrieval, "nmac_detection": {"positives": int(y.sum()), "n": int(len(y)), "protocol": "leave-one-report-out", "results": det},
        "encoder": {"model": MINILM, "revision": MINILM_REV}, "environment": environment(),
    })


if __name__ == "__main__":
    main()
