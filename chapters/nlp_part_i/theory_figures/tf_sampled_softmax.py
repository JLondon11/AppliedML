"""Figure: sampled softmax with real skip-gram logits.

Model: 100-d skip-gram (negative sampling) trained on the 25,000 IMDb training reviews. For the
centre word 'special' and its observed context 'effects', the logit of every vocabulary word v is
the dot product of the centre word's input vector and v's output vector (gensim syn1neg).
Negatives are drawn from the unigram distribution raised to the 0.75 power, as in training.
(a) distribution of all V logits, with the true context and one draw of S = 20 negatives marked;
(b) median and 5th-95th percentiles, over 2,000 independent draws for S = 5, 20 and 100, the loss -log p(c | w) estimated by the
plain candidate-set softmax and with the normalizer estimated by importance sampling,
Z_hat = sum_s exp(l_s - log(S Q(s))) (the log-Q correction that sampled softmax applies),
against the exact full-softmax loss.
The model was trained with negative sampling, so its full softmax is used here as a well-defined
reference distribution, not as the objective it optimized. Writes results/sampled_softmax.json.
"""
import sys
import numpy as np
from tf_common import HERE, SEED, imdb_word2vec, write
sys.path.insert(0, str(HERE.parent / "case_studies"))
from common import GREEN, NAVY, ORANGE, SLATE, VIOLET, figure_style, panel, save_figure  # noqa: E402

CENTRE, CONTEXT, DRAWS = "special", "effects", 2000
m = imdb_word2vec()
wv = m.wv
counts = np.array([wv.get_vecattr(w, "count") for w in wv.index_to_key], dtype=float)
Q = counts ** 0.75; Q /= Q.sum()
logits = m.syn1neg @ wv[CENTRE]
c = wv.key_to_index[CONTEXT]
lse = np.log(np.exp(logits - logits.max()).sum()) + logits.max()
exact = float(lse - logits[c])
rng = np.random.default_rng(SEED)
res = {}
for S in (5, 20, 100):
    plain, corr = [], []
    for _ in range(DRAWS):
        s = rng.choice(len(Q), size=S, p=Q)
        # plain candidate-set softmax: true context plus the negatives (accidental hits removed)
        cand = np.concatenate([[c], s[s != c]])
        l = logits[cand]
        plain.append(float(np.log(np.exp(l - l.max()).sum()) + l.max() - l[0]))
        # log-Q correction: sum_s exp(l_s - log(S Q_s)) is an importance-sampling estimate of Z
        ls = logits[s] - np.log(S * Q[s])
        corr.append(float(np.log(np.exp(ls - ls.max()).sum()) + ls.max() - logits[c]))
    res[S] = {"plain_mean": float(np.mean(plain)), "plain_sd": float(np.std(plain)),
              "corrected_mean": float(np.mean(corr)), "corrected_sd": float(np.std(corr)), "plain": plain, "corrected": corr}
    print(S, exact, res[S]["plain_mean"], res[S]["corrected_mean"], flush=True)
one = rng.choice(len(Q), size=20, p=Q)
rank = int((logits > logits[c]).sum()) + 1

plt = figure_style()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"wspace": 0.35, "width_ratios": [1, 1.15]})
ax = axs[0]
ax.hist(logits, bins=80, color=SLATE, alpha=0.8)
ax.vlines(logits[one], 0, ax.get_ylim()[1] * 0.12, color=NAVY, lw=0.9, label="20 sampled negatives")
ax.axvline(logits[c], color=ORANGE, lw=1.6, label=f"true context ({CONTEXT})")
ax.set_xlabel(f"Logit for centre word '{CENTRE}'"); ax.set_ylabel(f"Vocabulary words (V = {len(Q):,})")
ax.legend(loc="upper left", fontsize=6.5, frameon=False)
panel(ax, "a")
ax = axs[1]
for i, S in enumerate((5, 20, 100)):
    for j, (key, col, lab) in enumerate((("plain", VIOLET, "candidate-set softmax, no correction"),
                                         ("corrected", GREEN, r"importance-sampled normalizer ($\log SQ$ correction)"))):
        v = np.array(res[S][key]); lo, med, hi = np.percentile(v, [5, 50, 95])
        x = i + (j - 0.5) * 0.28
        ax.vlines(x, lo, hi, color=col, lw=1.6)
        ax.plot(x, med, "o", color=col, ms=5, label=lab if i == 0 else None)
ax.axhline(exact, color=ORANGE, lw=1.3, ls="--")
ax.text(1.5, exact + 0.55, "exact full-softmax loss", color=ORANGE, fontsize=6.5, va="bottom", ha="center")
ax.set_xticks(range(3)); ax.set_xticklabels([f"S = {S}" for S in (5, 20, 100)]); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel(r"Estimated loss $-\log p(\mathrm{context}\mid\mathrm{centre})$")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), fontsize=6.5, frameon=False, ncol=1)
panel(ax, "b")
save_figure(fig, HERE / "figures", "tf_sampled_softmax_imdb")
write("sampled_softmax", {"centre": CENTRE, "context": CONTEXT, "vocab": len(Q), "exact_loss": exact,
                          "context_logit_rank": rank, "draws": DRAWS,
                          "estimates": {S: {k: v for k, v in r.items() if k not in ("plain", "corrected")} for S, r in res.items()}})
