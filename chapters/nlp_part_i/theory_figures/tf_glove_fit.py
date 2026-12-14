"""Figure: the GloVe weighted least-squares objective on a real corpus.

GloVe is trained on the CISI abstracts with exactly the settings of the GloVe case study
(u02_glove_cisi: 100 dimensions, window 10 with harmonic weighting, min count 2, 50 AdaGrad epochs,
x_max = 100, alpha = 0.75). (a) distribution of the nonzero co-occurrence counts X_ij, with the
weighting function f(X) on a second axis; (b) fitted score w_i.w~_j + b_i + b~_j against log X_ij for
a random sample of 6,000 pairs, coloured by weight. Writes results/glove_fit.json.
"""
import sys
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from tf_common import HERE, SEED, write
sys.path.insert(0, str(HERE.parent / "case_studies"))
from common import NAVY, ORANGE, SLATE, figure_style, panel, save_figure  # noqa: E402
from retrieval_common import load_cisi, tokenize, train_glove  # noqa: E402

docs, _, _ = load_cisi()
sents = [tokenize(docs[i]) for i in docs]
_, hist, info, fit = train_glove(sents, dim=100, window=10, min_count=2, epochs=50, return_fit=True)
X, F, S = fit["count"].astype(float), fit["weight"].astype(float), fit["score"].astype(float)
L = np.log(X)
w_r2 = 1 - np.sum(F * (S - L) ** 2) / np.sum(F * (L - np.average(L, weights=F)) ** 2)
share_small = float(np.mean(X < 1)); share_full = float(np.mean(X >= 100))
weight_share_small = float(F[X < 1].sum() / F.sum())
rng = np.random.default_rng(SEED)
idx = rng.choice(len(X), 6000, replace=False)

plt = figure_style()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"wspace": 0.45})
ax = axs[0]
bins = np.logspace(np.log10(X.min()), np.log10(X.max()), 50)
ax.hist(X, bins=bins, color=SLATE)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"Co-occurrence count $X_{ij}$ (harmonic-weighted)"); ax.set_ylabel("Word pairs")
ax2 = ax.twinx()
xs = np.logspace(np.log10(X.min()), np.log10(X.max()), 200)
ax2.plot(xs, np.minimum((xs / 100) ** 0.75, 1), color=ORANGE, lw=1.5)
ax2.set_ylabel(r"Weight $f(X_{ij})$", color=ORANGE); ax2.set_ylim(0, 1.05)
panel(ax, "a")
ax = axs[1]
sc = ax.scatter(L[idx], S[idx], c=F[idx], cmap=LinearSegmentedColormap.from_list("w", ["#D5D9E0", "#7A8CA8", NAVY]), s=3, norm=PowerNorm(0.35, vmin=0, vmax=1), rasterized=True)
lim = [min(L.min(), S[idx].min()), max(L.max(), S[idx].max())]
ax.plot(lim, lim, color="black", lw=0.8, ls="--")
ax.set_xlabel(r"$\log X_{ij}$"); ax.set_ylabel(r"Fitted score $w_i^\top\tilde{w}_j + b_i + \tilde{b}_j$")
cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03); cb.set_label(r"$f(X_{ij})$", fontsize=7)
panel(ax, "b")
save_figure(fig, HERE / "figures", "tf_glove_objective_cisi")
write("glove_fit", {"corpus": "CISI abstracts", "nonzero_pairs": info["nonzero_pairs"], "vocab": info["vocab"],
                    "weighted_r2": float(w_r2), "share_pairs_count_below_1": share_small, "share_pairs_at_full_weight": share_full,
                    "weight_share_of_pairs_below_1": weight_share_small, "final_loss_per_pair": hist[-1]})
print(info, w_r2, share_small, share_full, weight_share_small)
