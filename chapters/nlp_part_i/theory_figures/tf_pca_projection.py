"""Figure: what a principal-component projection keeps of a real embedding space.

Uses the 5,000 most frequent words of the 100-d GloVe vectors (gensim keeps them in frequency
order). (a) fraction of variance explained by each principal component and cumulatively;
(b) neighbourhood preservation: for projections onto the first k components, the share of each
word's 10 nearest neighbours (cosine similarity in 100 dimensions) that remain among its 10
nearest neighbours after projection. Writes results/pca_projection.json.
"""
import numpy as np
import sys
from tf_common import HERE, glove, write
sys.path.insert(0, str(HERE.parent / "case_studies"))
from common import NAVY, ORANGE, SLATE, figure_style, panel, save_figure  # noqa: E402

N, K = 5000, 10
kv = glove()
X = np.asarray(kv.vectors[:N], dtype=np.float64)
Xc = X - X.mean(0)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
var = S ** 2 / (S ** 2).sum()


def knn(Z):
    Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    sim = Zn @ Zn.T
    np.fill_diagonal(sim, -np.inf)
    return np.argpartition(-sim, K, axis=1)[:, :K]


ref = knn(Xc)
dims = [2, 5, 10, 20, 50, 100]
keep = {}
for k in dims:
    nb = knn(Xc @ Vt[:k].T)
    keep[k] = float(np.mean([len(set(ref[i]) & set(nb[i])) / K for i in range(N)]))
    print(k, keep[k], flush=True)

plt = figure_style()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"wspace": 0.38})
ax = axs[0]
c = np.arange(1, len(var) + 1)
ax.bar(c, var, color=SLATE, width=0.9, label="each component")
ax2 = ax.twinx()
ax2.plot(c, np.cumsum(var), color=NAVY, lw=1.4, label="cumulative")
ax2.set_ylim(0, 1.02); ax2.set_ylabel("Cumulative share", color=NAVY)
ax.set_xlabel("Principal component"); ax.set_ylabel("Share of variance")
ax.set_xlim(0, 101)
panel(ax, "a")
ax = axs[1]
ax.plot(dims, [keep[k] for k in dims], color=ORANGE, marker="o", ms=4, lw=1.3)
for k in dims:
    ax.annotate(f"{keep[k]:.2f}", (k, keep[k]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7)
ax.set_xscale("log"); ax.set_xticks(dims); ax.set_xticklabels(dims)
ax.set_ylim(0, 1.08); ax.set_xlabel("Dimensions kept"); ax.set_ylabel("Share of 10 nearest neighbours kept")
panel(ax, "b")
save_figure(fig, HERE / "figures", "tf_glove_pca_neighbourhoods")
write("pca_projection", {"n_words": N, "k_neighbours": K, "variance_pc1": float(var[0]), "variance_pc2": float(var[1]),
                         "cumulative_2": float(var[:2].sum()), "cumulative_10": float(var[:10].sum()),
                         "cumulative_50": float(var[:50].sum()), "neighbours_kept": keep})
