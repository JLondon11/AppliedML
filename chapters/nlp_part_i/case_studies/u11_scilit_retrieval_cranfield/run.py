"""Case Study: Semantic Scientific Literature Retrieval System (Cranfield collection).

Compares sparse lexical retrieval (TF-IDF, BM25) with dense retrieval built from
representations learned on the collection itself (LSA via truncated SVD of TF-IDF;
IDF-weighted mean fastText subword vectors) and with reciprocal-rank fusion of BM25
and fastText. Pretrained sentence encoders are not used in this run.

Data: Cranfield aeronautics collection, 1,400 abstracts, 225 queries, 1,611 relevant
(query, document) pairs (binary in the TREC-format distribution).
Metrics per query: AP, nDCG@10, Recall@k (k = 1..100); 95% bootstrap CIs over queries;
paired bootstrap p-values; failure analysis of queries where fusion loses to BM25.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import FastText
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import SEED, average_precision, bootstrap_ci, environment, ndcg_at_k, paired_bootstrap_p, recall_at_k, seed_everything, write_json  # noqa: E402
from retrieval_common import BM25Ranker, FusionRanker, MeanEmbeddingRanker, TfidfRanker, evaluate, idf_table, load_cranfield, tokenize  # noqa: E402

HERE = Path(__file__).resolve().parent
KS = list(range(1, 101))


class LSARanker(TfidfRanker):
    def __init__(self, ids, texts, dim=200):
        super().__init__(ids, texts)
        self.svd = TruncatedSVD(dim, random_state=SEED).fit(self.D)
        Z = self.svd.transform(self.D)
        self.Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)

    def score(self, query):
        z = self.svd.transform(self.vec.transform([query]))[0]
        return self.Z @ (z / (np.linalg.norm(z) + 1e-9))


def metrics(ranked, rel):
    relset = set(rel)
    out = {"AP": average_precision(ranked, relset), "nDCG@10": ndcg_at_k(ranked, rel, 10)}
    for k in KS:
        out[f"R@{k}"] = recall_at_k(ranked, relset, k)
    return out


def main():
    seed_everything()
    docs, queries, qrels = load_cranfield()
    ids = list(docs)
    texts = [docs[i] for i in ids]
    sents = [tokenize(t) for t in texts]
    ft = FastText(sents, vector_size=100, window=5, min_count=2, sg=1, min_n=3, max_n=6, epochs=30, workers=1, seed=SEED)
    vocab_all = {t for q in queries.values() for t in tokenize(q)} | {t for s in sents for t in s}
    ft_vecs = {w: ft.wv[w] for w in vocab_all}  # subword composition gives vectors for unseen query terms
    idf = idf_table(texts)
    R = {
        "TF-IDF": TfidfRanker(ids, texts),
        "BM25": BM25Ranker(ids, texts),
        "LSA (200d)": LSARanker(ids, texts),
        "fastText mean": MeanEmbeddingRanker(ids, texts, ft_vecs, idf),
    }
    R["BM25 + fastText (RRF)"] = FusionRanker([R["BM25"], R["fastText mean"]])

    qs = list(queries)
    per_query, summary = {}, {}
    for name, r in R.items():
        res = evaluate(r, ids, queries, qrels, metrics)
        per_query[name] = res
        summary[name] = {}
        for mname in ("AP", "nDCG@10", "R@10", "R@100"):
            v = np.array([res[q][mname] for q in qs])
            summary[name][mname] = {"mean": float(v.mean()), "ci95": bootstrap_ci(v)}
        summary[name]["recall_curve"] = [float(np.mean([res[q][f"R@{k}"] for q in qs])) for k in KS]
        summary[name]["recall_curve_ci95"] = [bootstrap_ci([res[q][f"R@{k}"] for q in qs], reps=500) for k in (10, 25, 50, 100)]
        print(name, {k: round(v["mean"], 4) for k, v in summary[name].items() if isinstance(v, dict)})

    tests = {}
    for a, b in (("BM25", "TF-IDF"), ("fastText mean", "BM25"), ("LSA (200d)", "BM25"), ("BM25 + fastText (RRF)", "BM25")):
        va, vb = [per_query[a][q]["AP"] for q in qs], [per_query[b][q]["AP"] for q in qs]
        tests[f"{a} vs {b} (AP)"] = {"mean_diff": float(np.mean(va) - np.mean(vb)), "p_paired_bootstrap": paired_bootstrap_p(va, vb),
                                     "wins": int(sum(x > y for x, y in zip(va, vb))), "losses": int(sum(x < y for x, y in zip(va, vb)))}

    # Failure analysis: queries where fusion loses most against BM25
    diffs = sorted(((per_query["BM25 + fastText (RRF)"][q]["AP"] - per_query["BM25"][q]["AP"], q) for q in qs))
    failures = [{"query_id": q, "query": queries[q], "delta_AP": d, "n_relevant": len(qrels[q]),
                 "bm25_AP": per_query["BM25"][q]["AP"]} for d, q in diffs[:10]]

    rows = []
    for n in R:
        for q in qs:
            rows.append({"query_id": q, "method": n, "AP": per_query[n][q]["AP"], "nDCG@10": per_query[n][q]["nDCG@10"],
                         **{f"R@{k}": per_query[n][q][f"R@{k}"] for k in (1, 5, 10, 20, 50, 100)}})
    (HERE / "results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(HERE / "results/per_query_metrics.csv", index=False)
    write_json(HERE / "results/metrics.json", {
        "dataset": "Cranfield (TREC-format distribution)", "documents": len(ids), "queries": len(qs),
        "relevant_pairs": int(sum(len(v) for v in qrels.values())),
        "fasttext": {"dim": 100, "window": 5, "sg": 1, "min_n": 3, "max_n": 6, "epochs": 30},
        "lsa_dim": 200, "rrf_k": 60, "summary": summary, "paired_tests": tests, "largest_fusion_losses": failures,
        "environment": environment(),
    })
    for f in failures[:5]:
        print(round(f["delta_AP"], 3), f["query"][:90])


if __name__ == "__main__":
    main()
