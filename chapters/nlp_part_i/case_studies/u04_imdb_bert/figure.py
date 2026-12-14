"""Figure for Application: Movie Review Sentiment Analysis Using BERT (IMDb).

Reads results/metrics.json and results/matched_test_probabilities.csv (2,000 official test reviews).
(a) reliability diagram (confidence bins of width 0.1 over [0.5, 1]) for the three matched-budget models;
(b) accuracy by review-length tertile and negation presence.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LIGHT, NAVY, SLATE, figure_style, panel, save_figure  # noqa: E402

HERE = Path(__file__).resolve().parent
m = json.loads((HERE / "results/metrics.json").read_text())["matched_budget"]["results"]
P = pd.read_csv(HERE / "results/matched_test_probabilities.csv")
y = P.label.values
styles = {"TF-IDF + LR": (SLATE, "s", "-"), "Word2Vec mean + LR": (SLATE, "o", ":"), "BERT-mini fine-tuned": (NAVY, "D", "-")}
plt = figure_style()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.3]})
ax = axes[0]
edges = np.linspace(0.5, 1.0, 6)
for name, (c, mk, ls) in styles.items():
    p = P[name].values
    conf = np.maximum(p, 1 - p)
    corr = ((p >= 0.5).astype(int) == y)
    xs, ys = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (conf > a) & (conf <= b) if a > 0.5 else (conf >= a) & (conf <= b)
        if sel.sum() >= 10:
            xs.append(conf[sel].mean()); ys.append(corr[sel].mean())
    ax.plot(xs, ys, marker=mk, color=c, ls=ls, lw=1.2, ms=4, mfc="white" if mk == "o" else c,
            label=f"{name.replace(' fine-tuned', '')} (ECE {m[name]['ece_10bin']:.3f})")
ax.plot([0.5, 1], [0.5, 1], color=SLATE, lw=0.7, alpha=0.6)
ax.set_xlim(0.5, 1); ax.set_ylim(0.5, 1.0); ax.set_aspect("equal")
ax.set_xlabel("Mean predicted confidence"); ax.set_ylabel("Observed accuracy")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), frameon=False, fontsize=7)
panel(ax, "a")
ax = axes[1]
strata = ["length_short", "length_medium", "length_long", "negation_absent", "negation_present"]
labels = ["Short", "Medium", "Long", "No negation", "Negation"]
x = np.arange(len(strata)) + np.array([0, 0, 0, 0.6, 0.6])
w = 0.26
for k, (name, (c, mk, ls)) in enumerate(styles.items()):
    vals = [m[name]["accuracy_by_stratum"][s] for s in strata]
    ax.bar(x + (k - 1) * w, vals, w, color=c if name != "Word2Vec mean + LR" else LIGHT, edgecolor="white" if name == "TF-IDF + LR" else c, lw=0.6,
           hatch="//" if name == "TF-IDF + LR" else None, label=name.replace(" fine-tuned", ""))
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylim(0.6, 0.95); ax.set_ylabel("Test accuracy")
ax.legend(loc="upper center", bbox_to_anchor=(0.55, -0.12), ncol=3, frameon=False, fontsize=7)
panel(ax, "b")
fig.tight_layout()
save_figure(fig, HERE / "figures", "u04_imdb_calibration_strata")
