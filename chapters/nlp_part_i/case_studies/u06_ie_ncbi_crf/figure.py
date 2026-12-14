"""Figure for the information-extraction worked application (NCBI Disease, CRF).

Reads results/test_token_marginals.jsonl, results/test_span_predictions.csv, results/metrics.json.
(a) CRF posterior marginals P(y_t | x) for NCBI test sentence 335, with gold spans outlined;
    the sentence is selected because it contains one exact match and one boundary error.
(b) span-level precision-recall as the minimum-marginal confidence threshold varies,
    with the dictionary baseline as a single operating point.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CRIMSON, GREEN, NAVY, SLATE, figure_style, panel, save_figure  # noqa: E402

HERE = Path(__file__).resolve().parent
SENT = 335
rec = [json.loads(l) for l in open(HERE / "results/test_token_marginals.jsonl")][SENT]
spans = pd.read_csv(HERE / "results/test_span_predictions.csv")
m = json.loads((HERE / "results/metrics.json").read_text())
labels = ["B-Disease", "I-Disease", "O"]
P = np.array([[mg[l] for mg in rec["marginals"]] for l in labels])
plt = figure_style()
fig = plt.figure(figsize=(7.4, 3.6))
gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1], wspace=0.7)
ax = fig.add_subplot(gs[0])
cmap = LinearSegmentedColormap.from_list("navy", ["#FFFFFF", NAVY])
im = ax.imshow(P, cmap=cmap, vmin=0, vmax=1, aspect="auto")
ax.set_yticks(range(3)); ax.set_yticklabels(["B", "I", "O"])
ax.set_xticks(range(len(rec["tokens"]))); ax.set_xticklabels(rec["tokens"], rotation=55, ha="right", fontsize=7.5)
ax.tick_params(length=0)
gold = [(a, b) for a, b, _ in __import__("biomed_common").bio_spans(rec["gold"])]
for a, b in gold:
    ax.add_patch(Rectangle((a - 0.5, -0.5), b - a, 2, fill=False, ec=GREEN, lw=1.6))
for t, (g, p) in enumerate(zip(rec["gold"], rec["pred"])):
    if g != p:
        ax.plot(t, -0.85, marker="v", color=CRIMSON, ms=5, ls="none")
ax.set_ylim(2.5, -1.05)
ax.text(len(rec["tokens"]) - 0.5, -0.85, "  tag error", color=CRIMSON, va="center", ha="left", fontsize=7)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label(r"$P(y_t\mid \mathbf{x})$")
ax.spines[["top", "right"]].set_visible(False)
panel(ax, "a")
ax = fig.add_subplot(gs[1])
pred = spans[spans.predicted].sort_values("confidence", ascending=False)
ngold = int(spans.gold.sum())
tp = pred.gold.cumsum().values
prec = tp / np.arange(1, len(pred) + 1)
recall = tp / ngold
ax.plot(recall, prec, color=NAVY, lw=1.4, label=f"CRF (F1 {m['crf_test']['f1']:.3f})")
d = m["dictionary_baseline_test"]
ax.plot([d["recall"]], [d["precision"]], marker="s", color=SLATE, ls="none", ms=6, label=f"Dictionary (F1 {d['f1']:.3f})")
c = m["crf_test"]
ax.plot([c["recall"]], [c["precision"]], marker="o", color=NAVY, ls="none", ms=5)
ax.set_xlim(0, 1); ax.set_ylim(0.4, 1.01)
ax.set_xlabel("Span recall"); ax.set_ylabel("Span precision")
ax.legend(loc="lower left", frameon=False, fontsize=7)
panel(ax, "b")
save_figure(fig, HERE / "figures", "u06_ncbi_crf_marginals_pr")
