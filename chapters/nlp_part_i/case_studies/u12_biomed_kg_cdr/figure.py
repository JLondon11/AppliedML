"""Figure for Case Study: Biomedical Knowledge Graph and Literature Mining System (BC5CDR).

Reads results/metrics.json and results/relation_pr_curve_gold_entities.csv.
(a) CID relation precision-recall with gold entities, with co-occurrence baselines and the
    selected operating point; (b) measured F1 after each pipeline stage on the 500
    development abstracts (document-bootstrap 95% CIs), showing error propagation.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CRIMSON, GREEN, NAVY, SLATE, VIOLET, figure_style, panel, save_figure  # noqa: E402

HERE = Path(__file__).resolve().parent
m = json.loads((HERE / "results/metrics.json").read_text())
pr = pd.read_csv(HERE / "results/relation_pr_curve_gold_entities.csv")
plt = figure_style()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
ax.plot(pr.recall, pr.precision, color=NAVY, lw=1.3, label="Relation classifier")
op = m["stages"]["3 relations, gold entities"]
ax.plot(op["recall"], op["precision"], "o", color=NAVY, ms=5, label="Selected threshold")
b1, b2 = m["baselines"]["document co-occurrence (gold entities)"], m["baselines"]["sentence co-occurrence (gold entities)"]
ax.plot(b1["recall"], b1["precision"], "s", color=SLATE, ms=5, label="Document co-occurrence")
ax.plot(b2["recall"], b2["precision"], "^", color=SLATE, ms=5, label="Sentence co-occurrence")
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1); ax.set_xlabel("Relation recall"); ax.set_ylabel("Relation precision")
ax.legend(loc="upper right", frameon=False, fontsize=7)
panel(ax, "a")
ax = axes[1]
names = ["1 mention detection (span F1)", "2 normalized concepts (doc-level F1)", "3 relations, predicted entities"]
labels = ["Mentions", "MeSH concepts", "CID edges"]
vals = [m["stages"][n]["f1"] for n in names]
cis = [m["stages"][n]["ci95"] for n in names]
x = range(len(names))
ax.plot(x, vals, color=NAVY, lw=1.2, marker="o", ms=5, label="End-to-end pipeline")
ax.errorbar(x, vals, yerr=[[v - c[0] for v, c in zip(vals, cis)], [c[1] - v for v, c in zip(vals, cis)]], fmt="none", ecolor=VIOLET, capsize=3)
g = m["stages"]["3 relations, gold entities"]
ax.errorbar([2], [g["f1"]], yerr=[[g["f1"] - g["ci95"][0]], [g["ci95"][1] - g["f1"]]], fmt="D", color=GREEN, ecolor=VIOLET, capsize=3, ms=5,
            label="CID edges, gold entities")
ax.annotate("", xy=(2, vals[2] + 0.015), xytext=(2, g["f1"] - 0.02), arrowprops=dict(arrowstyle="<->", color=CRIMSON, lw=1))
ax.text(2.08, (vals[2] + g["f1"]) / 2, f"entity-error\nloss {g['f1'] - vals[2]:.2f}", color=CRIMSON, fontsize=7, va="center")
ax.set_xticks(list(x)); ax.set_xticklabels(labels); ax.set_xlim(-0.3, 2.75)
ax.set_ylim(0, 1); ax.set_ylabel("F1 (95% CI)")
ax.legend(loc="upper right", frameon=False, fontsize=7)
panel(ax, "b")
fig.tight_layout()
save_figure(fig, HERE / "figures", "u12_cdr_kg_relation_pr_error_propagation")
