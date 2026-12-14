"""Figure: K-nearest neighbours by cosine similarity depend on the training corpus.

For three words with a general and a film-specific sense (score, plot, shot), lists the K = 5
nearest neighbours and their cosine similarities in (a) the general-purpose 100-d GloVe vectors
(Wikipedia + Gigaword) and (b) 100-d skip-gram vectors trained on the 25,000 IMDb training reviews.
Writes results/knn_domain.json.
"""
import sys
import numpy as np
from tf_common import HERE, glove, imdb_word2vec, write
sys.path.insert(0, str(HERE.parent / "case_studies"))
from common import NAVY, ORANGE, figure_style, panel, save_figure  # noqa: E402

WORDS, K = ["score", "plot", "shot"], 5
models = {"GloVe, Wikipedia + Gigaword": glove(), "Skip-gram, IMDb reviews": imdb_word2vec().wv}
out = {name: {w: [(n, float(s)) for n, s in kv.most_similar(w, topn=K)] for w in WORDS} for name, kv in models.items()}

plt = figure_style()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.6), sharex=True, gridspec_kw={"wspace": 0.55})
for ax, (name, res), col, letter in zip(axs, out.items(), (NAVY, ORANGE), "ab"):
    labels, vals, y, ticks = [], [], 0, []
    for w in WORDS:
        for n, s in res[w]:
            labels.append(n); vals.append(s); ticks.append(y); y += 1
        y += 0.8
    ax.barh(ticks, vals, color=col, height=0.75)
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7); ax.invert_yaxis()
    for i, w in enumerate(WORDS):
        mid = np.mean(ticks[i * K:(i + 1) * K])
        ax.text(0.99, mid, f"query:\n{w}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, color=col)
    ax.set_xlim(0, 1); ax.set_xlabel("Cosine similarity to the query")
    ax.set_title(name, fontsize=8.5)
    panel(ax, letter)
save_figure(fig, HERE / "figures", "tf_knn_corpus_dependence")
write("knn_domain", {"k": K, "neighbours": out})
