"""Figure for the BiLSTM sentiment worked application (UCI Sentiment Labelled Sentences).

Reads results/occlusion_attributions.jsonl and results/metrics.json.
(a) occlusion attribution for three held-out IMDb test sentences (indices 196, 241, 257 of the
    in-domain test set): change in P(positive) when the token is replaced by an unknown token;
    positive values push the prediction toward positive.
(b) accuracy in-domain and on each held-out source, TF-IDF+LR versus BiLSTM (mean +- SD, 3 seeds).
"""
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import NAVY, ORANGE, SLATE, VIOLET, figure_style, panel, save_figure  # noqa: E402

HERE = Path(__file__).resolve().parent
R = [json.loads(l) for l in open(HERE / "results/occlusion_attributions.jsonl")]
m = json.loads((HERE / "results/metrics.json").read_text())["results"]
plt = figure_style()
fig = plt.figure(figsize=(7.3, 3.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1], wspace=0.35)
ax = fig.add_subplot(gs[0])
cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#FFFFFF", NAVY])
rows = [196, 241, 257]
ax.set_xlim(-0.05, 5.6); ax.set_ylim(-0.6, len(rows) - 0.4)
for r_i, idx in enumerate(rows):
    r = R[idx]
    y = len(rows) - 1 - r_i
    x = 0.0
    for tok, d in zip(r["tokens"], r["occlusion_delta"]):
        t = ax.text(x, y, tok, ha="left", va="center", fontsize=7.5, color="white" if abs(d) > 0.55 else "black", zorder=3)
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(ax.transData.inverted())
        pad = 0.05
        w = bb.width + 2 * pad
        t.set_x(x + pad)
        ax.add_patch(plt.Rectangle((x, y - 0.32), w, 0.64, color=cmap((np.clip(d, -1, 1) + 1) / 2), lw=0, zorder=2))
        x += w + 0.05
    lab = "pos" if r["label"] == 1 else "neg"
    ax.text(x + 0.08, y, f"gold {lab}, $P$(pos) = {r['p_positive']:.2f}", va="center", fontsize=7, color=SLATE)
ax.axis("off")
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1))
cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.06, pad=0.04, aspect=40)
cb.set_label(r"$\Delta P(\mathrm{pos})$ from occluding the token")
panel(ax, "a")
ax = fig.add_subplot(gs[1])
cats = ["In-domain", "IMDb", "Yelp", "Amazon"]
tf = [m["in_domain"]["TF-IDF + LR"]["accuracy"]] + [m["leave_one_source_out"][c]["TF-IDF + LR"] for c in cats[1:]]
bl = [m["in_domain"]["BiLSTM"]["accuracy_mean"]] + [m["leave_one_source_out"][c]["BiLSTM_mean"] for c in cats[1:]]
sd = [m["in_domain"]["BiLSTM"]["accuracy_sd"]] + [m["leave_one_source_out"][c]["BiLSTM_sd"] for c in cats[1:]]
yy = np.arange(len(cats))
ax.plot(tf, yy + 0.12, "s", color=SLATE, ms=5, label="TF-IDF + LR")
ax.errorbar(bl, yy - 0.12, xerr=sd, fmt="o", color=NAVY, ecolor=VIOLET, capsize=3, ms=5, label="BiLSTM (3 seeds)")
ax.set_yticks(yy); ax.set_yticklabels(["In-domain", "Test: IMDb", "Test: Yelp", "Test: Amazon"])
ax.invert_yaxis(); ax.set_xlim(0.55, 0.9); ax.set_xlabel("Accuracy")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), frameon=False, fontsize=7, ncol=1)
panel(ax, "b")
save_figure(fig, HERE / "figures", "u05_bilstm_occlusion_domain_transfer")
