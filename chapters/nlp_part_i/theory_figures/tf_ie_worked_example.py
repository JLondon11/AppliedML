"""Figure: one PubMed abstract traced through the extraction pipeline of the BC5CDR case studies.

Abstract: PMID 9226773 (BC5CDR development set), 'Persistent nephrogenic diabetes insipidus
following lithium therapy'. Uses the stored CRF mentions of u08 (results/dev_predicted_mentions.jsonl),
the training-set normalization dictionary built exactly as in u12, and the stored knowledge-graph
edges of u12 (results/dev_predicted_kg_edges.csv) with its decision threshold.
(a) every distinct mention string in the abstract (gold or predicted): whether it is a gold mention,
whether the CRF found it with the exact gold span at least once, and whether normalization mapped
it to the gold MeSH identifier;
(b) the edges admitted to the graph for this abstract with their classifier scores, and the gold
chemical-induced-disease edges. Writes results/ie_worked_example.json.
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from tf_common import HERE, write
sys.path.insert(0, str(HERE.parent / "case_studies"))
from common import CRIMSON, GREEN, NAVY, ORANGE, SLATE, figure_style, panel, save_figure  # noqa: E402
from biomed_common import load_cdr  # noqa: E402

PMID = "9226773"
CS = HERE.parent / "case_studies"
train, dev = load_cdr("train"), load_cdr("devel")
norm = defaultdict(Counter)
for d in train:
    for e in d["entities"]:
        if e["mesh"] != "-1":
            norm[(e["text"].lower(), e["type"])][e["mesh"]] += 1
norm = {k: v.most_common(1)[0][0] for k, v in norm.items()}
doc = next(d for d in dev if d["pmid"] == PMID)
pred = next(json.loads(l)["mentions"] for l in open(CS / "u08_biomed_cdr_ner/results/dev_predicted_mentions.jsonl")
            if json.loads(l)["pmid"] == PMID)
thr = json.loads((CS / "u12_biomed_kg_cdr/results/metrics.json").read_text())["decision_threshold"]
edges = pd.read_csv(CS / "u12_biomed_kg_cdr/results/dev_predicted_kg_edges.csv", dtype={"pmid": str})
edges = edges[edges.pmid == PMID]

gold_spans = {(e["start"], e["end"], e["type"]) for e in doc["entities"]}
pred_spans = {(m["start"], m["end"], m["type"]) for m in pred}
rows = {}
for e in doc["entities"]:
    k = (e["text"].lower(), e["type"])
    r = rows.setdefault(k, {"gold": True, "mesh": e["mesh"], "found": False})
    r["found"] |= (e["start"], e["end"], e["type"]) in pred_spans
for m in pred:
    k = (m["text"].lower(), m["type"])
    rows.setdefault(k, {"gold": (m["start"], m["end"], m["type"]) in gold_spans, "mesh": None, "found": True})
for k, r in rows.items():
    r["normalized_to"] = norm.get(k, "TEXT:" + k[0])
    r["norm_ok"] = (r["mesh"] is not None) and r["normalized_to"] == r["mesh"]
names = {"D008094": "lithium", "D018500": "nephrogenic diabetes insipidus", "D011141": "polyuria",
         "D003681": "dehydration", "D006259": "head injury", "D014667": "vasopressin"}

plt = figure_style()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"wspace": 0.18, "width_ratios": [1.0, 1.15]})
ax = axs[0]
order = sorted(rows, key=lambda k: (k[1], k[0]))
cols = ["gold\nmention", "found by\nCRF", "mapped to\ngold MeSH"]
for i, k in enumerate(order):
    r = rows[k]
    vals = [r["gold"], r["found"], r["norm_ok"] if r["gold"] else None]
    for j, v in enumerate(vals):
        if v is None:
            ax.plot(j, i, marker="_", color=SLATE, ms=8)
        else:
            ax.plot(j, i, marker="o" if v else "x", color=GREEN if v else CRIMSON, ms=6 if v else 7, mew=1.6)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{k[0]} ({k[1][:4].lower()}.)" for k in order], fontsize=7)
ax.set_xticks(range(3)); ax.set_xticklabels(cols, fontsize=7); ax.xaxis.tick_top()
ax.set_xlim(-0.5, 2.5); ax.set_ylim(len(order) - 0.5, -0.5)
for s in ("left", "bottom"):
    ax.spines[s].set_visible(False)
ax.tick_params(length=0)
panel(ax, "a")
ax = axs[1]
lab, sc, col = [], [], []
for _, e in edges.sort_values("score", ascending=False).iterrows():
    dis = names.get(e.disease_mesh, e.disease_mesh.replace("TEXT:", "") + " (no MeSH ID)")
    lab.append(f"lithium $\\rightarrow$ {dis}"); sc.append(e.score)
    lost = e.disease_mesh.startswith("TEXT:") and e.disease_mesh[5:] in [names[g] for _, g in doc["relations"]]
    col.append(GREEN if e.in_gold else (CRIMSON if lost else SLATE))
y = np.arange(len(lab))
ax.barh(y, sc, color=col, height=0.42)
for yi, t in zip(y, lab):
    ax.text(0.0, yi - 0.33, t, color="black", fontsize=6.6, va="bottom", ha="left", zorder=5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})
ax.axvline(thr, color=ORANGE, ls="--", lw=1.2)
ax.set_yticks([]); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_ylim(len(lab) - 0.5, -1.05)
ax.text(thr, -0.9, f"threshold {thr:.2f}", color=ORANGE, fontsize=6.5, va="center", ha="center",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
ax.spines["left"].set_visible(False)
ax.set_xlabel("Relation classifier score")
gold_txt = "Gold edges: " + "; ".join(f"lithium $\\rightarrow$ {names[d_]}" for _, d_ in doc["relations"])
ax.text(0, -0.40, gold_txt, transform=ax.transAxes, fontsize=6.5, va="top")
ax.plot([], [], color=GREEN, lw=5, label="matches a gold edge")
ax.plot([], [], color=CRIMSON, lw=5, label="right relation, no MeSH ID")
ax.plot([], [], color=SLATE, lw=5, label="not a gold edge")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=6.4, frameon=False, ncol=2)
panel(ax, "b")
save_figure(fig, HERE / "figures", "tf_ie_worked_example_lithium")
write("ie_worked_example", {"pmid": PMID, "title": doc["text"].split(". ")[0], "threshold": thr,
                            "mentions": [{"text": k[0], "type": k[1], **r} for k, r in rows.items()],
                            "edges": edges.to_dict("records"), "gold_relations": doc["relations"]})
for k in order: print(k, rows[k])
