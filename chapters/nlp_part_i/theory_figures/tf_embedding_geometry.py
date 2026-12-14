"""Figure: semantic neighbourhoods in pretrained GloVe vectors (Section on word embeddings).

Twenty-four words from three domains (animals, vehicles, weather) are taken from the 100-d GloVe
vectors trained on Wikipedia 2014 + Gigaword 5. (a) their projection on the first two principal
components of these 24 vectors; (b) the 24 x 24 matrix of cosine similarities in the full
100-dimensional space, ordered by domain. Writes results/embedding_geometry.json.
"""
import numpy as np
from tf_common import HERE, glove, write
import sys
sys.path.insert(0, str(HERE.parent / "case_studies"))
from common import GREEN, NAVY, ORANGE, figure_style, panel, save_figure  # noqa: E402

GROUPS = {"animals": ["dog", "cat", "horse", "cow", "sheep", "lion", "tiger", "wolf"],
          "vehicles": ["car", "truck", "bus", "train", "bicycle", "motorcycle", "airplane", "boat"],
          "weather": ["rain", "snow", "wind", "storm", "fog", "sunshine", "thunder", "hail"]}
OFFSET = {"rain": (4, -5), "storm": (-4, 4), "boat": (4, -5), "airplane": (-4, 5), "cow": (4, -4), "sheep": (-4, 3),
          "wolf": (4, -4), "tiger": (-4, 5), "car": (-4, 0), "truck": (4, -4), "lion": (4, -3), "cat": (4, 4),
          "wind": (4, -3), "hail": (-4, 0), "train": (4, 3), "bus": (4, 3)}
COL = {"animals": GREEN, "vehicles": NAVY, "weather": ORANGE}
kv = glove()
words = [w for g in GROUPS.values() for w in g]
X = np.stack([kv[w] for w in words])
Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
C = Xn @ Xn.T
Xc = X - X.mean(0)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
P = Xc @ Vt[:2].T
lab = np.repeat(list(GROUPS), 8)
iu = np.triu_indices(len(words), 1)
same = lab[iu[0]] == lab[iu[1]]
within, between = float(C[iu][same].mean()), float(C[iu][~same].mean())
nn_same = float(np.mean([lab[np.argsort(-C[i])[1]] == lab[i] for i in range(len(words))]))

plt = figure_style()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.35})
ax = axs[0]
for g, ws in GROUPS.items():
    idx = [words.index(w) for w in ws]
    ax.scatter(P[idx, 0], P[idx, 1], color=COL[g], s=14, label=g, zorder=3)
    for i in idx:
        dx, dy = OFFSET.get(words[i], (3, 2))
        ax.annotate(words[i], P[i], xytext=(dx, dy), textcoords="offset points", fontsize=6.5, color=COL[g],
                    ha="right" if dx < 0 else "left", va="center")
ax.set_xlabel(f"PC 1 ({S[0]**2 / (S**2).sum():.0%} of variance)")
ax.set_ylabel(f"PC 2 ({S[1]**2 / (S**2).sum():.0%} of variance)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=7)
panel(ax, "a")
ax = axs[1]
from matplotlib.colors import LinearSegmentedColormap
im = ax.imshow(C, cmap=LinearSegmentedColormap.from_list("navy", ["#FFFFFF", NAVY]), vmin=0, vmax=1)
ax.set_xticks(range(len(words))); ax.set_xticklabels(words, rotation=90, fontsize=5.5)
ax.set_yticks(range(len(words))); ax.set_yticklabels(words, fontsize=5.5)
for k in (7.5, 15.5):
    ax.axhline(k, color="white", lw=1.2); ax.axvline(k, color="white", lw=1.2)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("Cosine similarity", fontsize=7); cb.ax.tick_params(labelsize=6)
panel(ax, "b")
save_figure(fig, HERE / "figures", "tf_glove_semantic_neighbourhoods")
write("embedding_geometry", {"groups": GROUPS, "mean_cosine_within": within, "mean_cosine_between": between,
                             "nearest_neighbour_same_group": nn_same,
                             "pc_variance": [float(v) for v in (S[:2] ** 2 / (S ** 2).sum())]})
print(within, between, nn_same)
