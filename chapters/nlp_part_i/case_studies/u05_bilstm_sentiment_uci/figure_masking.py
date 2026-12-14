"""Figure: padding and masking in the BiLSTM sentiment model (replaces the schematic masking figure).

Reads results/masking_experiment.json (written by masking_experiment.py) and rebuilds the
seed-1729 vocabulary exactly as run.train_bilstm does, so panel (a) shows the integer IDs the
model receives for the first eight sentences of its first training batch.
(a) token-ID matrix of those sentences, positions 0-19 of 40; 0 is padding;
(b) share of padding positions in each of the training batches of 32 sentences;
(c) in-domain test accuracy for the three pooling variants, one point per seed, with the mean.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GREEN, NAVY, ORANGE, SEED, SLATE, figure_style, panel, save_figure  # noqa: E402
from run import TOK, load  # noqa: E402

HERE = Path(__file__).resolve().parent
M = json.loads((HERE / "results/masking_experiment.json").read_text())
df = load()
strat = df.source + df.label.astype(str)
tr, _ = train_test_split(df, test_size=0.30, stratify=strat, random_state=SEED)
c = Counter(w for t in tr.text for w in TOK.findall(t.lower()))
stoi = {w: i + 2 for i, w in enumerate([w for w, n in c.items() if n >= 1])}
rows = M["first_batch"][:8]
SHOW = 20
ids = np.zeros((len(rows), SHOW), dtype=int)
for i, r in enumerate(rows):
    seq = [stoi.get(w, 1) for w in r["tokens"]][:SHOW]
    ids[i, :len(seq)] = seq

plt = figure_style()
fig = plt.figure(figsize=(7.4, 5.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.62, wspace=0.38)
ax = fig.add_subplot(gs[0, :])
ax.imshow((ids > 0).astype(int), cmap=ListedColormap(["#E9EBEE", "#C9D3E3"]), aspect="auto", vmin=0, vmax=1)
for i in range(ids.shape[0]):
    for j in range(SHOW):
        ax.text(j, i, str(ids[i, j]), ha="center", va="center", fontsize=7, color=NAVY if ids[i, j] else SLATE)
ax.set_xticks(range(0, SHOW, 2)); ax.set_xticklabels(range(0, SHOW, 2), fontsize=7)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([f"{r['source']} ({'pos' if r['label'] else 'neg'}), {len(r['tokens'])} tokens" for r in rows], fontsize=7)
ax.set_xticks(np.arange(-0.5, SHOW, 1), minor=True); ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
ax.grid(which="minor", color="white", lw=0.8); ax.tick_params(which="minor", length=0)
ax.set_xlabel(f"Token position (positions {SHOW} to 39 are padding in every row shown)")
panel(ax, "a")
ax = fig.add_subplot(gs[1, 0])
share = np.array(M["padding_share_per_batch"]) * 100
ax.hist(share, bins=np.arange(60, 80, 1.5), color=SLATE, edgecolor="white")
ax.axvline(M["padding_share_overall"] * 100, color=ORANGE, lw=1.3, ls="--")
ax.text(M["padding_share_overall"] * 100 + 0.4, ax.get_ylim()[1] * 0.9, "all training\nsentences", color=ORANGE, fontsize=7, va="top")
ax.set_xlabel("Padding positions in batch (%)"); ax.set_ylabel("Training batches")
panel(ax, "b")
ax = fig.add_subplot(gs[1, 1])
names = [("packed_masked", "packed,\nmasked mean", GREEN), ("padded_masked", "padded,\nmasked mean", NAVY), ("padded_unmasked", "padded,\nmean over all 40", ORANGE)]
for k, (key, lab, col) in enumerate(names):
    v = M["accuracy"][key]
    ax.scatter([k] * len(v), v, color=col, s=18, zorder=3)
    ax.hlines(np.mean(v), k - 0.22, k + 0.22, color=col, lw=2)
ax.set_xticks(range(3)); ax.set_xticklabels([n[1] for n in names], fontsize=7)
ax.set_xlim(-0.5, 2.5); ax.set_ylim(0.70, 0.84); ax.set_ylabel(f"Test accuracy (n = {M['test_n']})")
panel(ax, "c")
save_figure(fig, HERE / "figures", "u05_uci_padding_masking")
