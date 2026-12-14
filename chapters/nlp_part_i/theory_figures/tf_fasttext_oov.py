"""Figure: what fastText's subword vectors do for words it has never seen.

fastText is trained on the PubMed text of the fastText case study (u03: NCBI Disease train and
development sentences plus BC5CDR train and development abstracts) with the same settings:
skip-gram, 100 dimensions, window 5, min count 2, 10 negatives, 20 epochs, n-grams of 3 to 6.
(a) the four most frequent tokens of NCBI test disease mentions that are absent from the training
vocabulary, with the three nearest in-vocabulary words of their n-gram vectors;
(b) for every token of an NCBI test disease mention that is absent from the training vocabulary,
the share of its character n-grams (with the boundary symbols < and >) that occur in at least one
training-vocabulary word; only those n-grams can contribute trained information to its vector. Writes results/fasttext_oov.json.
"""
import sys
from collections import Counter

import numpy as np
from gensim.models import FastText
from gensim.models.fasttext import ft_ngram_hashes
from tf_common import HERE, SEED, write
sys.path.insert(0, str(HERE.parent / "case_studies"))
from common import GREEN, NAVY, ORANGE, SLATE, figure_style, panel, save_figure  # noqa: E402
from biomed_common import TOK, load_cdr, load_ncbi, bio_spans  # noqa: E402

train, dev, test = load_ncbi("train"), load_ncbi("devel"), load_ncbi("test")
corpus = [[w.lower() for w, _ in s] for s in train + dev]
for split in ("train", "devel"):
    for d in load_cdr(split):
        corpus.append([t.lower() for t in TOK.findall(d["text"])])
freq = Counter(t for s in corpus for t in s)
ft = FastText(corpus, vector_size=100, window=5, min_count=2, sg=1, negative=10, epochs=20, workers=1, seed=SEED,
              min_n=3, max_n=6)
wv = ft.wv
# tokens inside gold test mentions
ment = Counter()
for s in test:
    words = [w.lower() for w, _ in s]
    for a, b, _ in bio_spans([t for _, t in s]):
        ment.update(w for w in words[a:b] if w.isalpha() and len(w) > 3)
oov = [w for w, _ in ment.most_common() if w not in wv.key_to_index][:4]
nbrs = {w: [(n, float(c)) for n, c in wv.most_similar(w, topn=3)] for w in oov}


def ngrams(word):
    w = f"<{word}>"
    return {w[i:i + n] for n in range(wv.min_n, wv.max_n + 1) for i in range(len(w) - n + 1)}


seen = set().union(*(ngrams(w) for w in wv.index_to_key))
oov_all = [w for w in ment if w not in wv.key_to_index]
share = {w: len(ngrams(w) & seen) / len(ngrams(w)) for w in oov_all}
plt = figure_style()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"wspace": 0.75, "width_ratios": [1.1, 1]})
ax = axs[0]
y, ticks, labels, vals = 0, [], [], []
for w in oov:
    for n, c in nbrs[w]:
        ticks.append(y); labels.append(n); vals.append(c); y += 1
    y += 0.9
ax.barh(ticks, vals, color=GREEN, height=0.72)
ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7); ax.invert_yaxis()
for i, w in enumerate(oov):
    ax.text(1.02, np.mean(ticks[3 * i:3 * i + 3]), f"unseen:\n{w}", transform=ax.get_yaxis_transform(), ha="left",
            va="center", fontsize=7, color=NAVY, clip_on=False)
ax.set_xlim(0, 1); ax.set_xlabel("Cosine similarity (n-gram vector)")
panel(ax, "a")
ax = axs[1]
v = np.array(list(share.values()))
ax.hist(v, bins=np.linspace(0, 1, 21), color=SLATE, edgecolor="white")
for w in oov:
    ax.axvline(share[w], color=ORANGE, lw=1, ls="--")
    top = max(np.histogram(v, bins=np.linspace(0, 1, 21))[0])
    ax.text(share[w], top + 1.2 + 1.1 * (3 - oov.index(w)), w, color=ORANGE, fontsize=6.5, ha="center", va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
ax.set_xlabel("Share of its n-grams seen in training words")
ax.set_ylim(0, max(np.histogram(v, bins=np.linspace(0, 1, 21))[0]) + 6)
ax.set_ylabel(f"Unseen test-mention words (n = {len(v)})")
panel(ax, "b")
save_figure(fig, HERE / "figures", "tf_fasttext_unseen_words")
write("fasttext_oov", {"corpus_tokens": int(sum(freq.values())), "vocab": len(wv.key_to_index), "unseen_examples": nbrs,
                       "n_unseen_mention_words": len(oov_all), "ngram_share_seen": share,
                       "median_ngram_share": float(np.median(list(share.values()))),
                       "share_words_with_most_ngrams_seen": float(np.mean(np.array(list(share.values())) >= 0.5))})
print(nbrs); print(len(oov_all), np.median(list(share.values())), {w: share[w] for w in oov})
