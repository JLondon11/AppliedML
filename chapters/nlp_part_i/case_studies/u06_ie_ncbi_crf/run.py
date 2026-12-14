"""Information extraction worked application: disease-mention extraction with a linear-chain CRF.

Data: NCBI Disease Corpus, official splits (train 5,432 sentences / devel 923 / test 940;
960 test mentions). CRF L1/L2 coefficients are selected on devel span F1; the selected
model is refit on train and evaluated once on test. Outputs: per-token posterior
marginals P(y_t | x) for every test sentence, span predictions with confidence
(minimum marginal of the span's tokens), span-level P/R/F1 with document-free sentence
bootstrap CIs, and a dictionary (exact training-mention lookup) baseline.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn_crfsuite

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import environment, seed_everything, write_json  # noqa: E402
from biomed_common import bio_spans, grouped_bootstrap_f1, load_ncbi, sent_features, span_prf  # noqa: E402

HERE = Path(__file__).resolve().parent


def fit(train, c1, c2):
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=150, all_possible_transitions=True)
    crf.fit([sent_features([w for w, _ in s]) for s in train], [[t for _, t in s] for s in train])
    return crf


def dictionary_tagger(train):
    lex = set()
    for s in train:
        words = [w.lower() for w, _ in s]
        for a, b, _ in bio_spans([t for _, t in s]):
            lex.add(tuple(words[a:b]))
    maxlen = max(len(x) for x in lex)

    def tag(words):
        lw, out, i = [w.lower() for w in words], ["O"] * len(words), 0
        while i < len(words):
            for L in range(min(maxlen, len(words) - i), 0, -1):
                if tuple(lw[i:i + L]) in lex:
                    out[i] = "B-Disease"
                    for j in range(i + 1, i + L):
                        out[j] = "I-Disease"
                    i += L - 1
                    break
            i += 1
        return out
    return tag, len(lex)


def main():
    seed_everything()
    train, dev, test = load_ncbi("train"), load_ncbi("devel"), load_ncbi("test")
    grid = []
    for c1 in (0.05, 0.1, 0.3):
        for c2 in (0.01, 0.05, 0.1):
            crf = fit(train, c1, c2)
            pred = crf.predict([sent_features([w for w, _ in s]) for s in dev])
            f1 = span_prf([set(bio_spans([t for _, t in s])) for s in dev], [set(bio_spans(p)) for p in pred])["f1"]
            grid.append({"c1": c1, "c2": c2, "devel_f1": f1})
            print(c1, c2, round(f1, 4))
    best = max(grid, key=lambda r: r["devel_f1"])
    crf = fit(train, best["c1"], best["c2"])

    X = [sent_features([w for w, _ in s]) for s in test]
    pred = crf.predict(X)
    marg = crf.predict_marginals(X)
    gold = [set(bio_spans([t for _, t in s])) for s in test]
    pspans = [set(bio_spans(p)) for p in pred]
    crf_m = span_prf(gold, pspans)
    crf_m["f1_ci95"] = grouped_bootstrap_f1(gold, pspans)
    dtag, nlex = dictionary_tagger(train)
    dspans = [set(bio_spans(dtag([w for w, _ in s]))) for s in test]
    dic_m = span_prf(gold, dspans)
    dic_m["f1_ci95"] = grouped_bootstrap_f1(gold, dspans)
    print("CRF", crf_m, "\nDictionary", dic_m)

    rows = []
    for si, (s, p, mg) in enumerate(zip(test, pred, marg)):
        for (a, b, typ) in sorted(set(bio_spans(p)) | gold[si]):
            conf = float(min(mg[i][("B-" if i == a else "I-") + typ] for i in range(a, b))) if (a, b, typ) in pspans[si] else None
            rows.append({"sentence": si, "start": a, "end": b, "text": " ".join(w for w, _ in s[a:b]),
                         "gold": (a, b, typ) in gold[si], "predicted": (a, b, typ) in pspans[si], "confidence": conf})
    (HERE / "results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(HERE / "results/test_span_predictions.csv", index=False)
    with open(HERE / "results/test_token_marginals.jsonl", "w") as f:
        for si, (s, mg) in enumerate(zip(test, marg)):
            f.write(json.dumps({"sentence": si, "tokens": [w for w, _ in s], "gold": [t for _, t in s],
                                "pred": pred[si], "marginals": mg}) + "\n")
    top = sorted(crf.state_features_.items(), key=lambda kv: -kv[1])[:25]
    write_json(HERE / "results/metrics.json", {
        "dataset": "NCBI Disease Corpus (official CoNLL splits)",
        "sizes": {"train_sentences": len(train), "devel_sentences": len(dev), "test_sentences": len(test),
                  "test_gold_mentions": int(sum(len(g) for g in gold))},
        "grid": grid, "selected": best, "crf_test": crf_m, "dictionary_baseline_test": dic_m, "dictionary_size": nlex,
        "top_state_features": [{"feature": k[0], "label": k[1], "weight": v} for k, v in top],
        "ci": "bootstrap over test sentences, 1000 reps", "environment": environment(),
    })


if __name__ == "__main__":
    main()
