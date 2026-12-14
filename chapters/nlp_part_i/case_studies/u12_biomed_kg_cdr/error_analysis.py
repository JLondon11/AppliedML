"""Error analysis for the CDR knowledge-graph case study: relation F1 (gold entities) stratified
by the number of distinct chemicals in an abstract, best precision on the PR curve, and a check
that an example edge used in the text occurs in the corpus."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from biomed_common import load_cdr  # noqa: E402
from run import doc_entities_gold, pair_features  # noqa: E402

HERE = Path(__file__).resolve().parent
m = json.loads((HERE / "results/metrics.json").read_text())
train, dev = load_cdr("train"), load_cdr("devel")
X, y = [], []
for d in train:
    F, keys = pair_features(d, doc_entities_gold(d))
    X.append(F); y += [int(k in set(d["relations"])) for k in keys]
clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(np.vstack(X), np.array(y))
thr = m["decision_threshold"]
rows = []
for d in dev:
    ents = doc_entities_gold(d)
    F, keys = pair_features(d, ents)
    pred = {k for k, s in zip(keys, clf.predict_proba(F)[:, 1] if len(keys) else []) if s >= thr}
    gold = set(d["relations"])
    nchem = len({e["mesh"] for e in ents if e["type"] == "Chemical"})
    rows.append({"pmid": d["pmid"], "n_chem": nchem, "tp": len(pred & gold), "pred": len(pred), "gold": len(gold)})
r = pd.DataFrame(rows)
r["bin"] = pd.cut(r.n_chem, [0, 1, 2, 4, 100], labels=["1", "2", "3-4", "5+"])
strata = {}
for b, g in r.groupby("bin", observed=True):
    p, rc = g.tp.sum() / max(g.pred.sum(), 1), g.tp.sum() / max(g.gold.sum(), 1)
    strata[str(b)] = {"abstracts": int(len(g)), "precision": float(p), "recall": float(rc), "f1": float(2 * p * rc / (p + rc)) if p + rc else 0.0}
pr = pd.read_csv(HERE / "results/relation_pr_curve_gold_entities.csv")
lith = [(d["pmid"]) for d in dev + train if ("D008094", "D018500") in d["relations"]]
out = {"relation_f1_by_n_chemicals": strata, "max_precision_recall_ge_0.1": float(pr[pr.recall >= 0.1].precision.max()),
       "precision_at_recall_0.5": float(pr[pr.recall >= 0.5].precision.max()),
       "example_lithium_ndi_pmids": lith}
(HERE / "results/error_analysis.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
