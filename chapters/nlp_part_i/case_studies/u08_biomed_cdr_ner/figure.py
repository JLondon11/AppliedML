"""Figure for Case Study: Biomedical literature mining - BC5CDR mention recognition.

Reads results/metrics.json. (a) span F1 with document-bootstrap 95% CIs by entity type
for the CRF and the training-dictionary baseline; (b) recall on development mentions whose
surface string was seen versus unseen among training mentions.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import NAVY, SLATE, VIOLET, figure_style, panel, save_figure  # noqa: E402

HERE = Path(__file__).resolve().parent
m = json.loads((HERE / "results/metrics.json").read_text())
plt = figure_style()
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
ax = axes[0]
cats = ["Chemical", "Disease", "Overall"]
for off, (sysname, c, mk) in zip((-0.12, 0.12), (("CRF", NAVY, "o"), ("Dictionary", SLATE, "s"))):
    for i, t in enumerate(cats):
        r = m["results"][sysname][t]
        ax.errorbar(i + off, r["f1"], yerr=[[r["f1"] - r["f1_ci95"][0]], [r["f1_ci95"][1] - r["f1"]]], fmt=mk, color=c,
                    ecolor=VIOLET, capsize=3, ms=5, label=sysname if i == 0 else None)
ax.set_xticks(range(3)); ax.set_xticklabels(cats); ax.set_xlim(-0.5, 2.5)
ax.set_ylim(0.6, 0.9); ax.set_ylabel("Span F1 (95% CI)")
ax.legend(loc="upper right", frameon=False, handletextpad=1.2, borderaxespad=0.2)
panel(ax, "a")
ax = axes[1]
rs = m["recall_seen_unseen"]
groups = [("Chemical", "seen"), ("Chemical", "unseen"), ("Disease", "seen"), ("Disease", "unseen")]
x = np.arange(len(groups))
w = 0.36
crf = [rs[f"{t}|{s}"]["crf"] for t, s in groups]
dic = [rs[f"{t}|{s}"]["dictionary"] for t, s in groups]
ax.bar(x - w / 2, crf, w, color=NAVY, label="CRF")
ax.bar(x + w / 2, dic, w, color=SLATE, hatch="//", edgecolor="white", lw=0, label="Dictionary")
ax.set_xticks(x)
ax.set_xticklabels([f"{t}\n{s}\n$n$={rs[f'{t}|{s}']['n']}" for t, s in groups], fontsize=7)
for xi, v in zip(x, dic):
    if v == 0:
        ax.text(xi + w / 2, 0.02, "0", ha="center", va="bottom", fontsize=7, color=SLATE)
ax.set_ylim(0, 1.05); ax.set_ylabel("Mention recall")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, frameon=False)
panel(ax, "b")
fig.tight_layout()
save_figure(fig, HERE / "figures", "u08_cdr_ner_f1_seen_unseen")
