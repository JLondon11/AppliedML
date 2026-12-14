"""Figures for the NOAA Okeanos Explorer ROV application and its nested case study.

Reads results/metrics.json, results/test_annotations_predictions.csv, results/ex2205_dive01_depth_0p1hz.csv.
Case-study figure: (a) macro-F1 for phylum grounding of dive annotations: in-domain leave-dives-out (EX2306,
    mean +- SD over 5 folds) versus external cruise EX2205 (95% bootstrap CI);
Application figure: ROV Deep Discoverer depth during EX2205 Dive 01 with each biological annotation placed at
    its timestamp and the track depth interpolated at that time, marked by whether TF-IDF + LR assigned the annotator's phylum.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CRIMSON, GREEN, LIGHT, NAVY, ORANGE, SLATE, VIOLET, figure_style, panel, save_figure  # noqa: E402

HERE = Path(__file__).resolve().parent
m = json.loads((HERE / "results/metrics.json").read_text())
pr = pd.read_csv(HERE / "results/test_annotations_predictions.csv")
pr["time"] = pd.to_datetime(pr["time"], utc=True, format="mixed")
trk = pd.read_csv(HERE / "results/ex2205_dive01_depth_0p1hz.csv")
trk["time"] = pd.to_datetime(trk.UNIXTIME, unit="s", utc=True)
plt = figure_style()
style = json.loads((HERE / "results/annotation_style_analysis.json").read_text())

# ---------------- application figure: grounding notes in telemetry ----------------
fig, ax = plt.subplots(figsize=(6.4, 2.9))
t0 = trk.time.min()
trk["depth"] = trk.DEPTH.abs()
ax.plot((trk.time - t0).dt.total_seconds() / 3600, trk.depth, color=SLATE, lw=1.0, label="ROV depth (1 Hz track)")
d1 = pr[pr["Dive Name"].str.upper().str.startswith("EX2205_DIVE01")].copy()
hrs = (d1.time - t0).dt.total_seconds() / 3600
d1 = d1[(hrs >= 0) & (hrs <= (trk.time.max() - t0).total_seconds() / 3600)]
hrs = hrs.loc[d1.index]
# annotation depth = 1 Hz track depth interpolated at the annotation timestamp
d1["depth_m"] = np.interp(hrs, (trk.time - t0).dt.total_seconds() / 3600, trk.depth)
ok = d1["TF-IDF + LR"] == d1["label"]
ax.scatter(hrs[ok], d1.depth_m[ok], s=16, marker="o", color=GREEN, zorder=3, label=f"phylum correct ({ok.sum()})")
ax.scatter(hrs[~ok], d1.depth_m[~ok], s=18, marker="x", color=CRIMSON, zorder=3, label=f"phylum wrong ({(~ok).sum()})")
ax.invert_yaxis(); ax.set_xlabel("Hours since track start"); ax.set_ylabel("Depth (m)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.97), frameon=False, fontsize=7)
fig.tight_layout()
save_figure(fig, HERE / "figures", "u10_noaa_dive_annotation_grounding")

# ---------------- case-study figure: cross-cruise shift ----------------
fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.9), gridspec_kw={"width_ratios": [1.3, 1]})
ax = axes[0]
systems = ["Lexicon rules", "TF-IDF + LR", "MiniLM + LR"]
for y, s_ in enumerate(systems):
    cv = m["leave_dives_out_cv_EX2306"][s_]
    ex = m["external_test_metrics"][s_]
    ax.plot([cv["mean"], ex["macro_f1"]], [y, y], color="#C9CED6", lw=2, zorder=1)
    ax.errorbar(cv["mean"], y, xerr=cv["sd"], fmt="o", color=NAVY, ecolor=VIOLET, capsize=3, ms=5, zorder=2,
                label="EX2306 leave-dives-out" if y == 0 else None)
    lo, hi = ex["macro_f1_ci95"]
    ax.errorbar(ex["macro_f1"], y, xerr=[[ex["macro_f1"] - lo], [hi - ex["macro_f1"]]], fmt="s", color=ORANGE, ecolor=VIOLET,
                capsize=3, ms=5, zorder=2, label="EX2205 external cruise" if y == 0 else None)
mj = m["external_test_metrics"]["Majority class"]["macro_f1"]
ax.axvline(mj, color=SLATE, ls=":", lw=1)
ax.text(mj + 0.01, 2.45, "majority", color=SLATE, fontsize=7, va="center")
ax.set_yticks(range(3)); ax.set_yticklabels(["Lexicon", "TF-IDF + LR", "MiniLM + LR"]); ax.set_ylim(-0.6, 2.7)
ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Macro-F1 (phylum)")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), frameon=False, fontsize=7, ncol=1)
panel(ax, "a")
ax = axes[1]
cr = ["EX2306", "EX2205"]
x = np.arange(2)
w = 0.36
ax.bar(x - w / 2, [style[c]["share_naming_group"] for c in cr], w, color=NAVY, label="names an organism group")
ax.bar(x + w / 2, [style[c]["share_le2_words"] for c in cr], w, color=LIGHT, edgecolor=SLATE, lw=0.6, label="two words or fewer")
ax.set_xticks(x); ax.set_xticklabels(["EX2306 (train)", "EX2205 (test)"])
ax.set_ylim(0, 1); ax.set_ylabel("Share of annotation comments")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, fontsize=7)
panel(ax, "b")
fig.tight_layout()
save_figure(fig, HERE / "figures", "u10_noaa_cross_cruise_shift")
