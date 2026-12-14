"""Figure for Case Study: GloVe embeddings for scientific-literature retrieval (CISI).

Reads results/metrics.json, results/per_query_metrics.csv, results/glove_training_loss.csv.
(a) GloVe weighted least-squares loss by epoch; (b) MAP with 95% bootstrap CIs over the
76 judged queries; (c) paired per-query AP, GloVe versus Word2Vec skip-gram.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import NAVY, GREEN, ORANGE, SLATE, VIOLET, figure_style, panel, save_figure  # noqa: E402

HERE = Path(__file__).resolve().parent
m = json.loads((HERE / "results/metrics.json").read_text())
pq = pd.read_csv(HERE / "results/per_query_metrics.csv")
loss = pd.read_csv(HERE / "results/glove_training_loss.csv")
plt = figure_style()
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw={"width_ratios": [1, 1.25, 1]})

ax = axes[0]
ax.plot(loss.epoch, loss.weighted_lsq_loss, color=ORANGE, lw=1.4)
ax.set_xlabel("Epoch"); ax.set_ylabel(r"Mean $f(X_{ij})$-weighted loss")
panel(ax, "a")

ax = axes[1]
order = ["TF-IDF", "BM25", "Word2Vec (SGNS)", "GloVe", "BM25 + GloVe (RRF)"]
colors = [SLATE, SLATE, NAVY, NAVY, GREEN]
markers = ["s", "s", "o", "D", "^"]
for y, (name, c, mk) in enumerate(zip(order, colors, markers)):
    s = m["summary"][name]["AP"]
    ax.errorbar(s["mean"], y, xerr=[[s["mean"] - s["ci95"][0]], [s["ci95"][1] - s["mean"]]], fmt=mk, color=c,
                ecolor=VIOLET, elinewidth=1.2, capsize=2.5, ms=5)
ax.set_yticks(range(len(order))); ax.set_yticklabels(["TF-IDF", "BM25", "Word2Vec", "GloVe", "BM25+GloVe"])
ax.invert_yaxis(); ax.set_xlabel("MAP (95% bootstrap CI)")
ax.set_xlim(0.10, 0.25)
panel(ax, "b")

ax = axes[2]
g = pq[pq.method == "GloVe"].set_index("query_id").AP
w = pq[pq.method == "Word2Vec (SGNS)"].set_index("query_id").AP.loc[g.index]
better = w.values > g.values
ax.scatter(g[better], w[better], s=12, marker="o", facecolors="none", edgecolors=NAVY, lw=0.9, label="Word2Vec higher")
ax.scatter(g[~better], w[~better], s=12, marker="D", color=SLATE, lw=0, label="GloVe higher or tied")
lim = max(g.max(), w.max()) * 1.05
ax.plot([0, lim], [0, lim], color=SLATE, ls=":", lw=0.9)
ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
ax.set_xlabel("GloVe AP"); ax.set_ylabel("Word2Vec AP")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False, fontsize=7)
panel(ax, "c")
fig.tight_layout()
save_figure(fig, HERE / "figures", "u02_cisi_glove_word2vec_retrieval")
