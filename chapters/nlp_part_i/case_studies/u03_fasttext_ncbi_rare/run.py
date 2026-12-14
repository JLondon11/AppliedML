"""Case Study: FastText Subword Embeddings for Biomedical Terminology and Rare Vocabulary.

Question: does subword (character n-gram) composition improve recognition of disease
mentions whose words are rare or absent in the embedding corpus, relative to word-level
Word2Vec trained identically?

Embedding corpus (unlabeled PubMed text): NCBI Disease train+devel sentences and BC5CDR
train+devel abstracts. NCBI test text is excluded. Both models: skip-gram, dim 100,
window 5, min_count 2, 20 epochs, negative 10; fastText adds character n-grams 3-6.
Downstream task: NCBI Disease mention recognition with an identical multinomial logistic
regression B/I/O token classifier on concatenated embeddings of a +-2 token window
(plus an OOV indicator). Train: official NCBI train; test: official NCBI test (960 mentions).
Analysis: span P/R/F1 (sentence bootstrap CI) and test-mention recall stratified by the
minimum embedding-corpus frequency of the mention's tokens (bootstrap CI over mentions).
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import FastText, Word2Vec
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import SEED, bootstrap_ci, environment, seed_everything, write_json  # noqa: E402
from biomed_common import TOK, bio_spans, grouped_bootstrap_f1, load_cdr, load_ncbi, span_prf  # noqa: E402

HERE = Path(__file__).resolve().parent
BINS = [("0 (OOV)", 0, 0), ("1-4", 1, 4), ("5-19", 5, 19), ("20+", 20, 10 ** 9)]
LABELS = ["O", "B-Disease", "I-Disease"]


def main():
    seed_everything()
    train, dev, test = load_ncbi("train"), load_ncbi("devel"), load_ncbi("test")
    corpus = [[w.lower() for w, _ in s] for s in train + dev]
    for split in ("train", "devel"):
        for d in load_cdr(split):
            corpus.append([t.lower() for t in TOK.findall(d["text"])])
    freq = Counter(t for s in corpus for t in s)
    common = dict(vector_size=100, window=5, min_count=2, sg=1, negative=10, epochs=20, workers=1, seed=SEED)
    models = {"Word2Vec": Word2Vec(corpus, **common), "fastText": FastText(corpus, min_n=3, max_n=6, **common)}

    def featurize(sents, kv, subword):
        rows = []
        for s in sents:
            words = [w.lower() for w, _ in s]
            vecs, oov = [], []
            for w in words:
                if w in kv.key_to_index or subword:
                    vecs.append(kv[w]); oov.append(float(w not in kv.key_to_index))
                else:
                    vecs.append(np.zeros(100, dtype=np.float32)); oov.append(1.0)
            pad = np.zeros(100, dtype=np.float32)
            for i in range(len(words)):
                ctx = [vecs[j] if 0 <= j < len(words) else pad for j in range(i - 2, i + 3)]
                rows.append(np.concatenate(ctx + [np.array([oov[i]], dtype=np.float32)]))
        return np.vstack(rows)

    ytr = np.array([LABELS.index(t) for s in train for _, t in s])
    gold = [set(bio_spans([t for _, t in s])) for s in test]
    results, mention_rows = {}, []
    # rarity of each gold test mention: min corpus frequency over its tokens
    for si, s in enumerate(test):
        for a, b, _ in gold[si]:
            mention_rows.append({"sentence": si, "start": a, "end": b, "text": " ".join(w for w, _ in s[a:b]),
                                 "min_token_freq": int(min(freq.get(w.lower(), 0) for w, _ in s[a:b]))})
    mentions = pd.DataFrame(mention_rows)
    for name, model in models.items():
        sub = name == "fastText"
        Xtr = featurize(train, model.wv, sub)
        Xte = featurize(test, model.wv, sub)
        clf = LogisticRegression(max_iter=300, C=1.0).fit(Xtr, ytr)
        pt = clf.predict(Xte)
        pred, k = [], 0
        for s in test:
            tags = [LABELS[i] for i in pt[k:k + len(s)]]
            tags = ["B-Disease" if t == "I-Disease" and (j == 0 or tags[j - 1] == "O") else t for j, t in enumerate(tags)]
            pred.append(set(bio_spans(tags)))
            k += len(s)
        r = span_prf(gold, pred)
        r["f1_ci95"] = grouped_bootstrap_f1(gold, pred)
        mentions[f"found_{name}"] = [(row.start, row.end, "Disease") in pred[row.sentence] for row in mentions.itertuples()]
        r["recall_by_rarity"] = {}
        for lab, lo, hi in BINS:
            sel = mentions[(mentions.min_token_freq >= lo) & (mentions.min_token_freq <= hi)][f"found_{name}"].astype(float)
            r["recall_by_rarity"][lab] = {"n": int(len(sel)), "recall": float(sel.mean()) if len(sel) else None,
                                          "ci95": bootstrap_ci(sel.values) if len(sel) > 1 else None}
        results[name] = r
        print(name, round(r["f1"], 4), {k2: (v["n"], round(v["recall"], 3)) for k2, v in r["recall_by_rarity"].items()})

    # paired comparison on the rare stratum (min freq <= 4, including OOV)
    rare = mentions[mentions.min_token_freq <= 4]
    from common import paired_bootstrap_p
    test_rare = {"n": int(len(rare)),
                 "fastText_minus_Word2Vec_recall": float(rare.found_fastText.mean() - rare["found_Word2Vec"].mean()),
                 "p_paired_bootstrap": paired_bootstrap_p(rare.found_fastText.astype(float), rare["found_Word2Vec"].astype(float))}
    print("rare stratum", test_rare)
    (HERE / "results").mkdir(exist_ok=True)
    mentions.to_csv(HERE / "results/test_mentions_by_rarity.csv", index=False)
    write_json(HERE / "results/metrics.json", {
        "embedding_corpus": {"sentences_or_abstracts": len(corpus), "tokens": int(sum(freq.values())), "types": len(freq),
                             "sources": "NCBI Disease train+devel sentences; BC5CDR train+devel abstracts (NCBI test excluded)"},
        "embedding_hyperparameters": {**{k: v for k, v in common.items() if k != "workers"}, "fasttext_ngrams": [3, 6]},
        "task": "NCBI Disease official train -> official test; multinomial LR on +-2 window embeddings",
        "test_gold_mentions": int(len(mentions)), "results": results, "rare_stratum_test": test_rare,
        "environment": environment(),
    })


if __name__ == "__main__":
    main()
