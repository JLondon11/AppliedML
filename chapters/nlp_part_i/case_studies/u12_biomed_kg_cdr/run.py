"""Case Study: Biomedical Knowledge Graph and Literature Mining System (BC5CDR CID relations).

Builds a chemical-induced-disease (CID) knowledge graph from PubMed abstracts and measures
error propagation through the pipeline on the 500 held-out CDR development abstracts:

  stage 1  mention detection      CRF predictions from u08_biomed_cdr_ner (span F1)
  stage 2  concept normalization  mention text -> MeSH via a training-set dictionary
                                  (document-level concept F1 over (type, MeSH))
  stage 3  relation extraction    logistic regression over document-level chemical-disease
                                  concept pairs (features: co-occurrence, distance, cue words,
                                  title position, mention frequency), threshold chosen on a
                                  training-set hold-out
  graph    edges (chemical MeSH, disease MeSH) with PMID provenance, compared with gold CID.

Relation extraction is run twice: with gold entities (upper bound for the relation stage)
and with predicted entities (end-to-end). Baselines: document co-occurrence and sentence
co-occurrence. CIs: document bootstrap (1000 reps). Requires u08 results.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import SEED, environment, seed_everything, write_json  # noqa: E402
from biomed_common import load_cdr, sentence_spans  # noqa: E402

HERE = Path(__file__).resolve().parent
U08 = HERE.parent / "u08_biomed_cdr_ner" / "results"
CUES = re.compile(r"induc|caus|toxic|associat|produc|develop|follow|after|due to|adverse|side effect|result", re.I)


def doc_entities_gold(doc):
    return [{"start": e["start"], "end": e["end"], "type": e["type"], "mesh": e["mesh"]} for e in doc["entities"] if e["mesh"] != "-1"]


def pair_features(doc, ents):
    sents = sentence_spans(doc["text"])
    title_end = sents[0][1]

    def sent_of(pos):
        for k, (a, b) in enumerate(sents):
            if a <= pos < b:
                return k
        return len(sents) - 1

    chem, dis = defaultdict(list), defaultdict(list)
    for e in ents:
        (chem if e["type"] == "Chemical" else dis)[e["mesh"]].append(e)
    chem_counts = {k: len(v) for k, v in chem.items()}
    top_chem = max(chem_counts, key=chem_counts.get) if chem_counts else None
    feats, keys = [], []
    for c, cm in chem.items():
        for d, dm in dis.items():
            cs = {sent_of(e["start"]) for e in cm}
            ds = {sent_of(e["start"]) for e in dm}
            shared = cs & ds
            min_sd = min(abs(a - b) for a in cs for b in ds)
            min_char = min(abs(x["start"] - y["start"]) for x in cm for y in dm)
            cue = 0
            for k in shared:
                a, b = sents[k]
                cue += bool(CUES.search(doc["text"][a:b]))
            feats.append([len(shared), float(len(shared) > 0), min_sd, np.log1p(min_char), cue, float(cue > 0),
                          np.log1p(len(cm)), np.log1p(len(dm)), float(any(e["start"] < title_end for e in cm)),
                          float(any(e["start"] < title_end for e in dm)), float(c == top_chem), len(cs), len(ds)])
            keys.append((c, d))
    return np.array(feats, dtype=float).reshape(-1, 13), keys


def prf(gold, pred):
    tp = len(gold & pred)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "pred": len(pred), "gold": len(gold)}


def doc_bootstrap(gold_by_doc, pred_by_doc, reps=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    n, vals = len(gold_by_doc), []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        G = {(i, k, x) for i in idx for x in gold_by_doc[i] for k in [i]}
        # resampled documents duplicate: index edges by draw position to keep multiplicity
        G = {(j, x) for j, i in enumerate(idx) for x in gold_by_doc[i]}
        P = {(j, x) for j, i in enumerate(idx) for x in pred_by_doc[i]}
        vals.append(prf(G, P)["f1"])
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def main():
    seed_everything()
    train, dev = load_cdr("train"), load_cdr("devel")

    # ---- relation classifier on training documents with gold entities ----
    X, y, grp = [], [], []
    for di, d in enumerate(train):
        F, keys = pair_features(d, doc_entities_gold(d))
        gold = set(d["relations"])
        X.append(F); y += [int(k in gold) for k in keys]; grp += [di] * len(keys)
    X, y, grp = np.vstack(X), np.array(y), np.array(grp)
    fit_mask = grp < 400
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(X[fit_mask], y[fit_mask])
    p_hold = clf.predict_proba(X[~fit_mask])[:, 1]
    ths = np.linspace(0.05, 0.95, 91)
    f1s = []
    for t in ths:
        pr = p_hold >= t
        tp = (pr & (y[~fit_mask] == 1)).sum()
        f1s.append(2 * tp / (pr.sum() + (y[~fit_mask] == 1).sum()))
    thr = float(ths[int(np.argmax(f1s))])
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(X, y)

    # ---- normalization dictionary from training mentions ----
    norm = defaultdict(Counter)
    for d in train:
        for e in d["entities"]:
            if e["mesh"] != "-1":
                norm[(e["text"].lower(), e["type"])][e["mesh"]] += 1
    norm = {k: v.most_common(1)[0][0] for k, v in norm.items()}

    pred_mentions = {json.loads(l)["pmid"]: json.loads(l)["mentions"] for l in open(U08 / "dev_predicted_mentions.jsonl")}

    gold_edges, gold_concepts = [], []
    edges_goldent, edges_pred, edges_cooc, edges_sent, concepts_pred = [], [], [], [], []
    scores_goldent, labels_goldent = [], []
    norm_correct = norm_total = 0
    graph_rows = []
    for d in dev:
        g = set(d["relations"])
        gold_edges.append(g)
        gold_concepts.append({(e["type"], e["mesh"]) for e in doc_entities_gold(d)})
        ge = doc_entities_gold(d)
        F, keys = pair_features(d, ge)
        s = clf.predict_proba(F)[:, 1] if len(keys) else np.array([])
        edges_goldent.append({k for k, v in zip(keys, s) if v >= thr})
        scores_goldent += list(s); labels_goldent += [int(k in g) for k in keys]
        edges_cooc.append(set(keys))
        edges_sent.append({k for k, f in zip(keys, F) if f[1] > 0})
        # predicted-entity pipeline
        gold_span_mesh = {(e["start"], e["end"], e["type"]): e["mesh"] for e in d["entities"]}
        pe = []
        for m in pred_mentions[d["pmid"]]:
            mesh = norm.get((m["text"].lower(), m["type"]), "TEXT:" + m["text"].lower())
            pe.append({"start": m["start"], "end": m["end"], "type": m["type"], "mesh": mesh})
            gk = (m["start"], m["end"], m["type"])
            if gk in gold_span_mesh and gold_span_mesh[gk] != "-1":
                norm_total += 1
                norm_correct += mesh == gold_span_mesh[gk]
        concepts_pred.append({(e["type"], e["mesh"]) for e in pe})
        F2, keys2 = pair_features(d, pe)
        s2 = clf.predict_proba(F2)[:, 1] if len(keys2) else np.array([])
        e2 = {k for k, v in zip(keys2, s2) if v >= thr}
        edges_pred.append(e2)
        for (c, dz), v in zip(keys2, s2):
            if v >= thr:
                graph_rows.append({"pmid": d["pmid"], "chemical_mesh": c, "disease_mesh": dz, "score": float(v), "in_gold": (c, dz) in g})

    def flat(lst):
        return {(i, x) for i, s in enumerate(lst) for x in s}

    mention_f1 = json.loads((U08 / "metrics.json").read_text())["results"]["CRF"]["Overall"]
    stages = {
        "1 mention detection (span F1)": {"f1": mention_f1["f1"], "ci95": mention_f1["f1_ci95"]},
        "2 normalized concepts (doc-level F1)": {**prf(flat(gold_concepts), flat(concepts_pred)), "ci95": doc_bootstrap(gold_concepts, concepts_pred)},
        "3 relations, predicted entities": {**prf(flat(gold_edges), flat(edges_pred)), "ci95": doc_bootstrap(gold_edges, edges_pred)},
        "3 relations, gold entities": {**prf(flat(gold_edges), flat(edges_goldent)), "ci95": doc_bootstrap(gold_edges, edges_goldent)},
    }
    baselines = {
        "document co-occurrence (gold entities)": {**prf(flat(gold_edges), flat(edges_cooc)), "ci95": doc_bootstrap(gold_edges, edges_cooc)},
        "sentence co-occurrence (gold entities)": {**prf(flat(gold_edges), flat(edges_sent)), "ci95": doc_bootstrap(gold_edges, edges_sent)},
    }
    for k, v in {**stages, **baselines}.items():
        print(k, {a: round(b, 4) for a, b in v.items() if isinstance(b, float)})
    print("normalization accuracy on correctly detected mentions:", norm_correct / norm_total, norm_total)

    gold_graph = {x for s in gold_edges for x in s}
    pred_graph = {(r["chemical_mesh"], r["disease_mesh"]) for r in graph_rows}
    (HERE / "results").mkdir(exist_ok=True)
    pd.DataFrame(graph_rows).to_csv(HERE / "results/dev_predicted_kg_edges.csv", index=False)
    prec, rec, th = precision_recall_curve(labels_goldent, scores_goldent)
    pd.DataFrame({"precision": prec[:-1], "recall": rec[:-1], "threshold": th}).to_csv(HERE / "results/relation_pr_curve_gold_entities.csv", index=False)
    write_json(HERE / "results/metrics.json", {
        "dataset": "BioCreative V CDR: relation classifier trained on 500 training abstracts; evaluated on 500 development abstracts",
        "train_pairs": int(len(y)), "train_positive_pairs": int(y.sum()), "decision_threshold": thr,
        "feature_names": ["shared_sentences", "any_shared_sentence", "min_sentence_distance", "log_min_char_distance", "cue_sentences",
                          "any_cue", "log_chem_mentions", "log_dis_mentions", "chem_in_title", "dis_in_title", "is_top_chemical",
                          "chem_sentences", "dis_sentences"],
        "coefficients": clf.coef_[0].tolist(),
        "stages": stages, "baselines": baselines,
        "normalization_accuracy_on_detected_mentions": {"accuracy": norm_correct / norm_total, "n": norm_total},
        "graph": {"gold_unique_edges": len(gold_graph), "predicted_unique_edges": len(pred_graph),
                  "unique_edge_overlap": len(gold_graph & pred_graph),
                  "predicted_nodes": len({c for c, _ in pred_graph} | {d for _, d in pred_graph})},
        "environment": environment(),
    })


if __name__ == "__main__":
    main()
