"""Case Study: GloVe Embeddings for Scientific Literature Retrieval (CISI).

Question: do embeddings fitted to *global* co-occurrence statistics (GloVe) retrieve
relevant information-science abstracts better than embeddings fitted with a *local*
predictive objective (Word2Vec skip-gram with negative sampling) trained on the same
corpus, and how do both compare with lexical TF-IDF and BM25?

Data: CISI test collection, 1,460 abstracts, 76 queries with relevance judgments.
Both embedding models are trained only on the 1,460 document texts (no query text,
no relevance labels), so the evaluation is transductive over documents but free of
label leakage. Metrics: MAP, nDCG@10, P@10 per query; 95% bootstrap CIs over queries;
paired bootstrap p-values.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import SEED, average_precision, bootstrap_ci, environment, ndcg_at_k, paired_bootstrap_p, seed_everything, write_json  # noqa: E402
from retrieval_common import (BM25Ranker, FusionRanker, MeanEmbeddingRanker, TfidfRanker, evaluate, idf_table,  # noqa: E402
                              load_cisi, tokenize, train_glove)

HERE = Path(__file__).resolve().parent


def metrics(ranked, rel):
    relset = set(rel)
    return {"AP": average_precision(ranked, relset), "nDCG@10": ndcg_at_k(ranked, rel, 10),
            "P@10": len(set(ranked[:10]) & relset) / 10}


def main():
    seed_everything()
    docs, queries, qrels = load_cisi()
    ids = list(docs)
    texts = [docs[i] for i in ids]
    sents = [tokenize(t) for t in texts]
    idf = idf_table(texts)

    glove, glove_hist, glove_info = train_glove(sents, dim=100, window=10, min_count=2, epochs=50)
    w2v = Word2Vec(sents, vector_size=100, window=10, min_count=2, sg=1, negative=10, epochs=30, workers=1, seed=SEED)
    w2v_vecs = {w: w2v.wv[w] for w in w2v.wv.index_to_key}

    rankers = {
        "TF-IDF": TfidfRanker(ids, texts),
        "BM25": BM25Ranker(ids, texts),
        "Word2Vec (SGNS)": MeanEmbeddingRanker(ids, texts, w2v_vecs, idf),
        "GloVe": MeanEmbeddingRanker(ids, texts, glove, idf),
    }
    rankers["BM25 + GloVe (RRF)"] = FusionRanker([rankers["BM25"], rankers["GloVe"]])

    per_query, summary = {}, {}
    for name, r in rankers.items():
        res = evaluate(r, ids, queries, qrels, metrics)
        per_query[name] = res
        summary[name] = {}
        for m in ("AP", "nDCG@10", "P@10"):
            v = np.array([res[q][m] for q in queries])
            summary[name][m] = {"mean": float(v.mean()), "ci95": bootstrap_ci(v)}
        print(name, {m: round(summary[name][m]["mean"], 4) for m in summary[name]})

    qs = list(queries)
    tests = {}
    for a, bname in (("GloVe", "Word2Vec (SGNS)"), ("BM25", "GloVe"), ("BM25 + GloVe (RRF)", "BM25")):
        va = [per_query[a][q]["AP"] for q in qs]
        vb = [per_query[bname][q]["AP"] for q in qs]
        tests[f"{a} vs {bname} (AP)"] = {"mean_diff": float(np.mean(va) - np.mean(vb)), "p_paired_bootstrap": paired_bootstrap_p(va, vb)}

    rows = [{"query_id": q, "method": n, **per_query[n][q], "n_relevant": len(qrels[q])} for n in rankers for q in qs]
    (HERE / "results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(HERE / "results/per_query_metrics.csv", index=False)
    pd.DataFrame({"epoch": range(1, len(glove_hist) + 1), "weighted_lsq_loss": glove_hist}).to_csv(HERE / "results/glove_training_loss.csv", index=False)
    write_json(HERE / "results/metrics.json", {
        "dataset": "CISI test collection", "documents": len(ids), "queries_evaluated": len(qs),
        "relevant_pairs": int(sum(len(v) for v in qrels.values())),
        "glove": {"dim": 100, "window": 10, "min_count": 2, "epochs": 50, "x_max": 100, "alpha": 0.75, **glove_info},
        "word2vec": {"dim": 100, "window": 10, "min_count": 2, "sg": 1, "negative": 10, "epochs": 30},
        "summary": summary, "paired_tests": tests, "environment": environment(),
    })


if __name__ == "__main__":
    main()
