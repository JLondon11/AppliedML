"""Figure for Application: Translation from English to French (Tatoeba).

Reads results/training_history.csv, results/test_attention.jsonl and results/metrics.json.
(a) training and validation cross-entropy per epoch for both encoder-decoders;
(b) attention weights of the attention model for one held-out test sentence: the first test
    sentence of 5-7 source tokens whose output matches the reference exactly (among the 200 stored);
(c) corpus BLEU-4 by source-sentence length for the three systems.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import GREEN, NAVY, ORANGE, SLATE, figure_style, panel, save_figure  # noqa: E402

HERE = Path(__file__).resolve().parent
H = pd.read_csv(HERE / "results/training_history.csv")
m = json.loads((HERE / "results/metrics.json").read_text())["metrics"]
A = [json.loads(l) for l in open(HERE / "results/test_attention.jsonl")]
T = pd.read_csv(HERE / "results/test_translations.csv")
norm = lambda s: " ".join(re.findall(r"[\w']+|[^\w\s]", str(s).lower()))
exact = {i for i in range(len(T)) if norm(T["LSTM + attention"][i]) == norm(T.reference[i])}
pick = next(r for r in A if 5 <= len(r["src"]) <= 7 and r["i"] in exact)
plt = figure_style()
fig = plt.figure(figsize=(7.4, 2.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.05, 1], wspace=0.55)
ax = fig.add_subplot(gs[0])
for name, c in (("LSTM seq2seq", ORANGE), ("LSTM + attention", NAVY)):
    h = H[H.model == name]
    ax.plot(h.epoch, h.train_loss, color=c, ls="--", lw=1.1)
    ax.plot(h.epoch, h.valid_loss, color=c, ls="-", lw=1.3, label=name.replace("LSTM seq2seq", "LSTM (fixed context)"))
ax.plot([], [], color="black", ls="--", lw=1, label="training")
ax.plot([], [], color="black", ls="-", lw=1, label="validation")
ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy (nats/token)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), frameon=False, fontsize=6.5, ncol=2)
panel(ax, "a")
ax = fig.add_subplot(gs[1])
W = np.array(pick["attention"])[: len(pick["hyp"]) + 1]
cmap = LinearSegmentedColormap.from_list("navy", ["#FFFFFF", NAVY])
ax.imshow(W, cmap=cmap, vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(pick["src"]))); ax.set_xticklabels(pick["src"], rotation=50, ha="right", fontsize=7)
ax.set_yticks(range(W.shape[0])); ax.set_yticklabels(pick["hyp"] + [r"$\langle$eos$\rangle$"], fontsize=7)
ax.tick_params(length=0)
panel(ax, "b")
ax = fig.add_subplot(gs[2])
buckets = list(m["Word lookup"]["BLEU-4_by_source_length"])
x = np.arange(len(buckets))
for name, c, mk in (("Word lookup", SLATE, "s"), ("LSTM seq2seq", ORANGE, "o"), ("LSTM + attention", NAVY, "D")):
    ax.plot(x, [m[name]["BLEU-4_by_source_length"][b]["bleu"] for b in buckets], color=c, marker=mk, ms=4, lw=1.2,
            label=name.replace("LSTM seq2seq", "LSTM (fixed context)"))
ns = [m["Word lookup"]["BLEU-4_by_source_length"][b]["n"] for b in buckets]
ax.set_xticks(x); ax.set_xticklabels([f"{b}\n$n$={n}" for b, n in zip(buckets, ns)], fontsize=7)
ax.set_xlabel("Source length (tokens)"); ax.set_ylabel("BLEU-4")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False, fontsize=6.5)
panel(ax, "c")
save_figure(fig, HERE / "figures", "u07_tatoeba_loss_attention_bleu_length")
(HERE / "results/figure_attention_example.json").write_text(json.dumps({"index": pick["i"], "src": pick["src"], "hyp": pick["hyp"]}))
