"""Figures for the UAV application (NASA ASRS UAS reports).

Application figure (retrieval): per-query average precision for ten analyst information
needs, four retrieval systems plus the expected random-ranking AP (= relevant fraction).
Nested case-study figure (NMAC detection): leave-one-report-out ROC curves.
Reads results/retrieval_per_query.csv, results/nmac_loo_predictions.csv, results/metrics.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GREEN, NAVY, SLATE, VIOLET, figure_style, panel, save_figure  # noqa: E402

HERE = Path(__file__).resolve().parent
R = pd.read_csv(HERE / "results/retrieval_per_query.csv")
m = json.loads((HERE / "results/metrics.json").read_text())
plt = figure_style()

# ---- application figure ----
short = {"near mid-air collision between a drone and a manned aircraft": "NMAC encounter",
         "airborne conflict with another aircraft that was not a near miss": "Airborne conflict",
         "pilot took evasive action to avoid the drone": "Evasive action",
         "aircraft was damaged in the event": "Aircraft damaged",
         "loss of control or lost link with the unmanned aircraft": "Loss of control / link",
         "equipment malfunction or aircraft equipment problem": "Equipment problem",
         "software or automation contributed to the event": "Software / automation",
         "weather conditions contributed to the event": "Weather factor",
         "drone encountered while the aircraft was on final approach to land": "Final approach",
         "crew asked air traffic control for help or clarification": "ATC assistance"}
qs = list(short)
fig, ax = plt.subplots(figsize=(6.6, 3.4))
styles = {"TF-IDF": (SLATE, "s"), "BM25": (SLATE, "o"), "MiniLM dense": (NAVY, "D"), "BM25 + MiniLM (RRF)": (GREEN, "^")}
offs = np.linspace(-0.24, 0.24, len(styles))
for off, (name, (c, mk)) in zip(offs, styles.items()):
    g = R[R.method == name].set_index("query").loc[qs]
    face = c if mk != "o" else "none"
    ax.scatter(g.AP, np.arange(len(qs)) + off, marker=mk, s=22, facecolors=face, edgecolors=c, lw=1, label=f"{name} (MAP {m['retrieval'][name]['AP']['mean']:.2f})")
rnd = R[R.method == "Random (expected)"].set_index("query").loc[qs]
for i, v in enumerate(rnd.AP):
    ax.plot([v, v], [i - 0.38, i + 0.38], color=VIOLET, lw=1.2, label="Random ranking (expected AP)" if i == 0 else None)
n = R[R.method == "BM25"].set_index("query").loc[qs].n_relevant
ax.set_yticks(range(len(qs))); ax.set_yticklabels([f"{short[q]} ($n$={k})" for q, k in zip(qs, n)], fontsize=7.5)
ax.invert_yaxis(); ax.set_xlim(0, 1.02); ax.set_xlabel("Average precision over 50 ASRS reports")
ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.16), ncol=2, frameon=False, fontsize=7)
fig.tight_layout()
save_figure(fig, HERE / "figures", "u09_asrs_retrieval_per_query_ap")

# ---- nested case-study figure ----
P = pd.read_csv(HERE / "results/nmac_loo_predictions.csv")
fig, ax = plt.subplots(figsize=(3.6, 3.3))
for name, c, ls in (("TF-IDF + LR", GREEN, "-"), ("MiniLM + LR", NAVY, "--"), ("Keyword rule", SLATE, ":")):
    fpr, tpr, _ = roc_curve(P.nmac, P[name])
    d = m["nmac_detection"]["results"][name]
    ax.step(fpr, tpr, where="post", color=c, ls=ls, lw=1.4, label=f"{name}: AUC {d['auc']:.2f} [{d['auc_ci95'][0]:.2f}, {d['auc_ci95'][1]:.2f}]")
ax.plot([0, 1], [0, 1], color=SLATE, lw=0.7, alpha=0.6)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), frameon=False, fontsize=7)
fig.tight_layout()
save_figure(fig, HERE / "figures", "u09_asrs_nmac_detection_roc")
