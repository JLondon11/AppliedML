"""Figure for Case Study: Semantic Scientific Literature Retrieval System (Cranfield).

Reads results/metrics.json and results/per_query_metrics.csv.
(a) mean Recall@k (k = 1..100) over 225 queries for five retrieval systems;
(b) per-query AP change of BM25+fastText fusion relative to BM25, sorted (wins vs losses).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CRIMSON, GREEN, NAVY, SLATE, VIOLET, figure_style, panel, save_figure  # noqa: E402

HERE = Path(__file__).resolve().parent
m = json.loads((HERE / "results/metrics.json").read_text())
pq = pd.read_csv(HERE / "results/per_query_metrics.csv", dtype={"query_id": str})
plt = figure_style()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axes[0]
k = np.arange(1, 101)
styles = {"TF-IDF": (SLATE, ":"), "BM25": (SLATE, "-"), "LSA (200d)": (VIOLET, "--"), "fastText mean": (NAVY, "--"), "BM25 + fastText (RRF)": (GREEN, "-")}
for name, (c, ls) in styles.items():
    ax.plot(k, m["summary"][name]["recall_curve"], color=c, ls=ls, lw=1.3,
            label=f"{name.replace(' (RRF)', '')} (MAP {m['summary'][name]['AP']['mean']:.3f})")
ax.set_xscale("log"); ax.set_xlim(1, 100); ax.set_ylim(0, 0.8)
ax.set_xlabel("Cut-off $k$ (log scale)"); ax.set_ylabel("Mean Recall@$k$")
ax.legend(loc="upper left", frameon=False, fontsize=7)
panel(ax, "a")
ax = axes[1]
a = pq[pq.method == "BM25 + fastText (RRF)"].set_index("query_id").AP
b = pq[pq.method == "BM25"].set_index("query_id").AP.loc[a.index]
d = np.sort((a - b).values)
x = np.arange(len(d))
ax.bar(x[d < 0], d[d < 0], width=1.0, color=CRIMSON, lw=0, label=f"Fusion loses ({(d < 0).sum()})")
ax.bar(x[d > 0], d[d > 0], width=1.0, color=GREEN, lw=0, label=f"Fusion wins ({(d > 0).sum()})")
ax.axhline(0, color="black", lw=0.6)
ax.set_xlim(-1, len(d)); ax.set_xlabel("Queries sorted by $\\Delta$AP"); ax.set_ylabel(r"$\Delta$AP (fusion $-$ BM25)")
ax.legend(loc="upper left", frameon=False, fontsize=7)
panel(ax, "b")
fig.tight_layout()
save_figure(fig, HERE / "figures", "u11_cranfield_recall_fusion_delta")
