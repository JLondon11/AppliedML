"""Case Study: Biomedical Literature Mining - chemical and disease mention recognition (BC5CDR).

Data: BioCreative V CDR corpus. 500 training abstracts (5,203 chemical + 4,182 disease
mentions); the 500-abstract development set is held out as the untouched evaluation set
(the official test set is not part of the pinned mirror). CRF L1/L2 coefficients are
selected on the last 100 training abstracts; the selected configuration is refit on all
500 training abstracts. Baseline: longest-match dictionary of training mention strings.
Reported: per-type span P/R/F1 with document-level bootstrap CIs; recall split by whether
the gold mention string occurs among training mentions (seen) or not (unseen).
Predicted mentions are saved for the knowledge-graph case study (u12).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import sklearn_crfsuite

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import environment, seed_everything, write_json  # noqa: E402
from biomed_common import bio_spans, doc_to_bio, grouped_bootstrap_f1, load_cdr, sent_features, span_prf  # noqa: E402

HERE = Path(__file__).resolve().parent
TYPES = ("Chemical", "Disease")


def sents_of(docs):
    out = []
    for di, d in enumerate(docs):
        for s in doc_to_bio(d):
            s["doc"] = di
            out.append(s)
    return out


def fit(sents, c1, c2):
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=150, all_possible_transitions=True)
    crf.fit([sent_features([t[0] for t in s["tokens"]]) for s in sents], [s["tags"] for s in sents])
    return crf


def char_spans(s, tags):
    return {(s["tokens"][a][1], s["tokens"][b - 1][2], typ) for a, b, typ in bio_spans(tags)}


def per_doc(sents, tag_lists, n_docs):
    out = [set() for _ in range(n_docs)]
    for s, t in zip(sents, tag_lists):
        out[s["doc"]] |= char_spans(s, t)
    return out


def main():
    seed_everything()
    train_docs, dev_docs = load_cdr("train"), load_cdr("devel")
    tr_s, dv_s = sents_of(train_docs), sents_of(dev_docs)
    fit_s = [s for s in tr_s if s["doc"] < 400]
    sel_s = [s for s in tr_s if s["doc"] >= 400]
    grid = []
    for c1, c2 in ((0.05, 0.05), (0.1, 0.1), (0.3, 0.05)):
        crf = fit(fit_s, c1, c2)
        p = crf.predict([sent_features([t[0] for t in s["tokens"]]) for s in sel_s])
        f1 = span_prf([char_spans(s, s["tags"]) for s in sel_s], [char_spans(s, t) for s, t in zip(sel_s, p)])["f1"]
        grid.append({"c1": c1, "c2": c2, "selection_f1": f1})
        print(c1, c2, round(f1, 4))
    best = max(grid, key=lambda r: r["selection_f1"])
    crf = fit(tr_s, best["c1"], best["c2"])
    pred = crf.predict([sent_features([t[0] for t in s["tokens"]]) for s in dv_s])

    # Dictionary baseline (longest match over lowercased training mention token sequences)
    lex = {}
    for s in tr_s:
        words = [t[0].lower() for t in s["tokens"]]
        for a, b, typ in bio_spans(s["tags"]):
            lex[tuple(words[a:b])] = typ
    maxlen = max(map(len, lex))
    dpred = []
    for s in dv_s:
        w = [t[0].lower() for t in s["tokens"]]
        tags, i = ["O"] * len(w), 0
        while i < len(w):
            for L in range(min(maxlen, len(w) - i), 0, -1):
                if tuple(w[i:i + L]) in lex:
                    typ = lex[tuple(w[i:i + L])]
                    tags[i] = "B-" + typ
                    for j in range(i + 1, i + L):
                        tags[j] = "I-" + typ
                    i += L - 1
                    break
            i += 1
        dpred.append(tags)

    nd = len(dev_docs)
    gold = [{(e["start"], e["end"], e["type"]) for e in d["spans"]} for d in dev_docs]
    systems = {"CRF": per_doc(dv_s, pred, nd), "Dictionary": per_doc(dv_s, dpred, nd)}
    results = {}
    for name, P in systems.items():
        results[name] = {}
        for typ in TYPES + (None,):
            r = span_prf(gold, P, typ)
            r["f1_ci95"] = grouped_bootstrap_f1(gold, P, typ)
            results[name][typ or "Overall"] = r
        print(name, {k: round(v["f1"], 4) for k, v in results[name].items()})

    train_strings = {e["text"].lower() for d in train_docs for e in d["spans"]}
    seen_rows = []
    for di, d in enumerate(dev_docs):
        for e in d["spans"]:
            key = (e["start"], e["end"], e["type"])
            seen_rows.append({"doc": d["pmid"], "type": e["type"], "text": e["text"],
                              "seen_in_train": e["text"].lower() in train_strings,
                              "found_crf": key in systems["CRF"][di], "found_dictionary": key in systems["Dictionary"][di]})
    seen = pd.DataFrame(seen_rows)
    by_seen = seen.groupby(["type", "seen_in_train"])[["found_crf", "found_dictionary"]].agg(["mean", "count"])
    print(by_seen)

    (HERE / "results").mkdir(exist_ok=True)
    seen.to_csv(HERE / "results/dev_gold_mentions_recall.csv", index=False)
    with open(HERE / "results/dev_predicted_mentions.jsonl", "w") as f:
        for di, d in enumerate(dev_docs):
            ments = [{"start": a, "end": b, "type": t, "text": d["text"][a:b]} for a, b, t in sorted(systems["CRF"][di])]
            f.write(json.dumps({"pmid": d["pmid"], "mentions": ments}) + "\n")
    write_json(HERE / "results/metrics.json", {
        "dataset": "BioCreative V CDR (train 500 abstracts; development 500 abstracts held out)",
        "sizes": {"train_docs": len(train_docs), "dev_docs": nd, "train_sentences": len(tr_s), "dev_sentences": len(dv_s),
                  "dev_gold_mentions": int(sum(map(len, gold))),
                  "dev_gold_mentions_lost_to_tokenization": int(sum(map(len, gold)) - sum(t.startswith('B') for s in dv_s for t in s['tags']))},
        "selection_grid": grid, "selected": best, "results": results,
        "recall_seen_unseen": {f"{t}|{'seen' if s else 'unseen'}": {"n": int(g.shape[0]), "crf": float(g.found_crf.mean()),
                                                                     "dictionary": float(g.found_dictionary.mean())}
                               for (t, s), g in seen.groupby(["type", "seen_in_train"])},
        "ci": "bootstrap over development documents, 1000 reps", "environment": environment(),
    })


if __name__ == "__main__":
    main()
