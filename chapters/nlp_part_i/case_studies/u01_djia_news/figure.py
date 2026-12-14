"""Figure for Application: Prediction of the Dow Jones with News.

Reads only results/test_predictions.csv and results/metrics.json written by run.py.
(a) test-period ROC curves; (b) rolling 60-trading-day accuracy through the test period.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import NAVY, GREEN, SLATE, VIOLET, figure_style, panel, save_figure  # noqa: E402

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "results/test_predictions.csv", parse_dates=["Date"])
m = json.loads((HERE / "results/metrics.json").read_text())["metrics"]
y = df.Label.values
plt = figure_style()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1, 1.6]})
styles = {"TF-IDF + LR": (GREEN, "-"), "CNN-LSTM": (NAVY, "-"), "Label persistence": (SLATE, "--"), "Majority class": (SLATE, ":")}
ax = axes[0]
for name in ("TF-IDF + LR", "CNN-LSTM"):
    fpr, tpr, _ = roc_curve(y, df[name])
    lo, hi = m[name]["auc_ci95"]
    ax.plot(fpr, tpr, color=styles[name][0], lw=1.4, label=f"{name}: AUC {m[name]['auc']:.3f} [{lo:.2f}, {hi:.2f}]")
ax.plot([0, 1], [0, 1], color=SLATE, ls=":", lw=1.0, label="Chance")
ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), frameon=False, fontsize=7)
panel(ax, "a")
ax = axes[1]
for name, (c, ls) in styles.items():
    correct = pd.Series(((df[name] >= 0.5).astype(int) == y).astype(float).values, index=df.Date)
    ax.plot(correct.rolling(60).mean(), color=c, ls=ls, lw=1.2, label=name)
ax.axhline(0.5, color=VIOLET, lw=0.8)
ax.set_ylabel("Rolling 60-day accuracy"); ax.set_xlabel("Test trading day")
ax.set_ylim(0.3, 0.85)
ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=7)
panel(ax, "b")
for lab in ax.get_xticklabels():
    lab.set_rotation(30); lab.set_ha("right")
fig.tight_layout()
save_figure(fig, HERE / "figures", "u01_djia_test_roc_rolling_accuracy")
