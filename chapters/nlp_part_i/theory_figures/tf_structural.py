"""Structural and analytical theory figures (exact formulas, no fitted performance).

  tf_nce_correction        [fig:nlp1_nce_analytical] (a) NCE data posterior sigma(s - log kq) for
                           k = 1, 5, 20 noise samples; (b) the sampled-softmax correction -log(S Q(w))
                           for S = 20 across the real unigram^0.75 noise distribution of the IMDb
                           skip-gram vocabulary, by frequency rank
  tf_embedding_lookup      [fig:nlp1_embedding_matrix_scientific] (a) row selection from a V x d table,
                           coloured by the real IMDb skip-gram vector values, for a real token-ID sequence (first IMDb training review, u04 tokenizer
                           rule); (b) float32 storage 4Vd bytes for d = 64, 128, 256
  tf_attention_masks       [fig:31]  causal and bidirectional visibility masks, L = 12
  tf_readout_structures    [fig:18]  readout and target structures for four task types
Writes results/structural.json.
"""
import sys
import numpy as np
from matplotlib.colors import ListedColormap
from tf_common import HERE, imdb_word2vec, write
sys.path.insert(0, str(HERE.parent / "case_studies"))
from common import GREEN, NAVY, ORANGE, SLATE, VIOLET, figure_style, panel, save_figure  # noqa: E402

plt = figure_style()
LIGHT = "#E9EBEE"
out = {}
# ---- NCE posterior and sampled-softmax correction ----
m = imdb_word2vec(); wv = m.wv
counts = np.array([wv.get_vecattr(w, "count") for w in wv.index_to_key], dtype=float)
Q = counts ** 0.75; Q /= Q.sum()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"wspace": 0.35})
ax = axs[0]
s = np.linspace(-6, 6, 300)
for k, col in ((1, NAVY), (5, ORANGE), (20, GREEN)):
    ax.plot(s, 1 / (1 + k * np.exp(-s)), color=col, lw=1.5, label=f"$k={k}$")
ax.axhline(0.5, color=SLATE, lw=0.8, ls=":")
ax.set_xlabel(r"Unnormalized model score $s - \log q(w)$"); ax.set_ylabel(r"$P(D=1 \mid w, c)$")
ax.legend(fontsize=7, frameon=False, loc="upper left")
panel(ax, "a")
ax = axs[1]
rank = np.arange(1, len(Q) + 1)
ax.plot(rank, -np.log(20 * Q), color=VIOLET, lw=1.4)
ax.axhline(0, color=SLATE, lw=0.8, ls=":")
ax.set_xscale("log"); ax.set_xlabel(f"Frequency rank in the IMDb vocabulary (V = {len(Q):,})")
ax.set_ylabel(r"Correction $-\log(S\,Q(w))$, $S=20$")
panel(ax, "b")
save_figure(fig, HERE / "figures", "tf_nce_correction")
out["nce"] = {"vocab": len(Q), "correction_rank1": float(-np.log(20 * Q[0])), "correction_last": float(-np.log(20 * Q[-1])),
              "top_word": wv.index_to_key[0]}

# ---- embedding lookup and storage ----
import pandas as pd  # noqa: E402
import re  # noqa: E402
from tf_common import DATA  # noqa: E402
text = pd.read_parquet(DATA / "imdb/train.parquet").text.iloc[0].lower()
toks = re.findall(r"[a-z0-9']+", text)[:6]
ids = [wv.key_to_index.get(t, -1) for t in toks]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"wspace": 0.35, "width_ratios": [1.15, 1]})
ax = axs[0]
d = 8
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
CMAP = LinearSegmentedColormap.from_list("div", [NAVY, "#FFFFFF", ORANGE])
lim = float(np.abs(wv.vectors[[j for j in ids if j >= 0]][:, :d]).max())
NORM = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
for i, (t, j) in enumerate(zip(toks, ids)):
    ax.text(-0.6, -i, f"{t}", ha="right", va="center", fontsize=7, color=NAVY)
    ax.text(-0.15, -i, f"{j}", ha="right", va="center", fontsize=6.5, color=SLATE)
    vec = wv.vectors[j][:d] if j >= 0 else np.zeros(d)
    for k in range(d):
        ax.add_patch(plt.Rectangle((k * 0.32 + 0.3, -i - 0.36), 0.28, 0.72, color=CMAP(NORM(vec[k]))))
ax.text(1.6, 0.85, "rows of the $V \\times d$ table", ha="center", fontsize=7, color=NAVY)
ax.text(-0.6, 0.85, "token", ha="right", fontsize=7, color=NAVY); ax.text(-0.15, 0.85, "ID", ha="right", fontsize=7, color=SLATE)
ax.set_xlim(-2.4, 3.1); ax.set_ylim(-len(toks) + 0.4, 1.3); ax.axis("off")
ax.text(1.6, -len(toks) + 0.1, f"output: {len(toks)} $\\times$ $d$ matrix (first {d} of $d=100$ columns shown)", ha="center", fontsize=6.5, color=SLATE)
panel(ax, "a")
ax = axs[1]
V = np.linspace(0, 100_000, 200)
for dd, col in ((64, GREEN), (128, ORANGE), (256, NAVY)):
    ax.plot(V / 1000, 4 * V * dd / 2 ** 20, color=col, lw=1.5, label=f"$d={dd}$")
ax.set_xlabel("Vocabulary size (thousand words)"); ax.set_ylabel("float32 parameters (MiB)")
ax.legend(fontsize=7, frameon=False)
panel(ax, "b")
save_figure(fig, HERE / "figures", "tf_embedding_lookup")
out["lookup"] = {"tokens": toks, "ids": ids}

# ---- attention masks ----
L = 12
fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0), gridspec_kw={"wspace": 0.3})
for ax, M, letter, title in ((axs[0], np.tril(np.ones((L, L))), "a", "Causal (decoder)"), (axs[1], np.ones((L, L)), "b", "Bidirectional (encoder)")):
    ax.imshow(M, cmap=ListedColormap([LIGHT, NAVY]), vmin=0, vmax=1)
    ax.set_xticks(np.arange(-0.5, L, 1), minor=True); ax.set_yticks(np.arange(-0.5, L, 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.8); ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(0, L, 3)); ax.set_yticks(range(0, L, 3))
    ax.set_xlabel("Key position"); ax.set_ylabel("Query position"); ax.set_title(title, fontsize=8.5)
    panel(ax, letter)
save_figure(fig, HERE / "figures", "tf_attention_masks")

# ---- readout structures ----
toks = ["[CLS]", "patient", "developed", "a", "fever", "[SEP]"]
fig, axs = plt.subplots(2, 2, figsize=(7.4, 4.6), gridspec_kw={"hspace": 0.75, "wspace": 0.45})
ax = axs[0, 0]
M = np.zeros((3, 6)); M[0, 0] = 1
ax.imshow(M, cmap=ListedColormap([LIGHT, NAVY]), aspect="auto")
ax.set_yticks(range(3)); ax.set_yticklabels(["negative", "neutral", "positive"], fontsize=7)
ax.set_xticks(range(6)); ax.set_xticklabels(toks, rotation=35, ha="right", fontsize=7)
ax.set_title("Sequence classification: [CLS] output only", fontsize=8); panel(ax, "a")
ax = axs[0, 1]
M = np.eye(6)
ax.imshow(M, cmap=ListedColormap([LIGHT, NAVY]), aspect="auto")
ax.set_yticks(range(6)); ax.set_yticklabels(["-", "O", "O", "O", "B-Disease", "-"], fontsize=7)
ax.set_xticks(range(6)); ax.set_xticklabels(toks, rotation=35, ha="right", fontsize=7)
ax.set_title("Token tagging: one label per token", fontsize=8); panel(ax, "b")
ax = axs[1, 0]
start = np.zeros(6); start[4] = 1
ax.bar(range(6), start, color=[ORANGE if v else LIGHT for v in start])
ax.set_xticks(range(6)); ax.set_xticklabels(toks, rotation=35, ha="right", fontsize=7)
ax.set_ylabel("Answer-start target", fontsize=7); ax.set_yticks([0, 1])
ax.set_title("Extractive QA: span-boundary target", fontsize=8); panel(ax, "c")
ax = axs[1, 1]
pair = ["[CLS]", "fever", "[SEP]", "infection", "likely", "[SEP]"]
seg = np.array([[0, 0, 0, 1, 1, 1]])
ax.imshow(seg, cmap=ListedColormap([NAVY, GREEN]), aspect="auto")
for k, t in enumerate(pair):
    ax.text(k, 0, t, ha="center", va="center", color="white", fontsize=6.4)
ax.set_yticks([]); ax.set_xticks([1, 4]); ax.set_xticklabels(["segment A", "segment B"], fontsize=7)
ax.set_title("Sentence pair: segment embeddings", fontsize=8); panel(ax, "d")
save_figure(fig, HERE / "figures", "tf_readout_structures")
write("structural", out)
print(out)
