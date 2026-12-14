"""Figure for Case Study: FastText subword embeddings for biomedical rare vocabulary (NCBI Disease).

Reads results/metrics.json. (a) test-mention recall by the minimum embedding-corpus frequency
of the mention's tokens, Word2Vec versus fastText (95% bootstrap CIs over mentions);
(b) overall span precision, recall and F1 for both embeddings (F1 with sentence-bootstrap CI).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GREEN, NAVY, VIOLET, figure_style, panel, save_figure  # noqa: E402

HERE = Path(__file__).resolve().parent
m = json.loads((HERE / "results/metrics.json").read_text())
R = m["results"]
plt = figure_style()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axes[0]
bins = list(R["Word2Vec"]["recall_by_rarity"])
x = np.arange(len(bins))
for off, name, c, mk in ((-0.1, "Word2Vec", NAVY, "o"), (0.1, "fastText", GREEN, "D")):
    rr = R[name]["recall_by_rarity"]
    y = [rr[b]["recall"] for b in bins]
    lo = [rr[b]["recall"] - rr[b]["ci95"][0] for b in bins]
    hi = [rr[b]["ci95"][1] - rr[b]["recall"] for b in bins]
    ax.errorbar(x + off, y, yerr=[lo, hi], fmt=mk + "-", color=c, ecolor=VIOLET, capsize=3, ms=5, lw=1.1, label=name)
ax.set_xticks(x); ax.set_xticklabels([f"{b}\n$n$={R['Word2Vec']['recall_by_rarity'][b]['n']}" for b in bins])
ax.set_xlabel("Minimum token frequency in embedding corpus"); ax.set_ylabel("Test mention recall")
ax.set_ylim(0, 0.85); ax.legend(loc="upper left", frameon=False)
panel(ax, "a")
ax = axes[1]
metrics = ["precision", "recall", "f1"]
w = 0.36
for off, name, c, hatch in ((-w / 2, "Word2Vec", NAVY, None), (w / 2, "fastText", GREEN, "//")):
    vals = [R[name][k] for k in metrics]
    ax.bar(np.arange(3) + off, vals, w, color=c, hatch=hatch, edgecolor="white", lw=0, label=name)
    lo, hi = R[name]["f1_ci95"]
    ax.errorbar(2 + off, R[name]["f1"], yerr=[[R[name]["f1"] - lo], [hi - R[name]["f1"]]], fmt="none", ecolor=VIOLET, capsize=3)
ax.set_xticks(range(3)); ax.set_xticklabels(["Precision", "Recall", "F1"]); ax.set_ylim(0, 0.8)
ax.set_ylabel("Span score (test)"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False)
panel(ax, "b")
fig.tight_layout()
save_figure(fig, HERE / "figures", "u03_ncbi_fasttext_word2vec_rarity_recall")
