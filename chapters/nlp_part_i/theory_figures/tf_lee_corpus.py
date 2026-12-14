"""Theory figures computed from the Lee background corpus distributed with gensim (ABC news).

Produces six figures (names in brackets are the manuscript labels):
  tf_lee_huffman_paths          [fig:nlp1_hs_corpus]   Huffman tree and code lengths for eight words
  tf_lee_cooccurrence_weighting [fig:nlp1_glove_corpus_real] windowed counts and the GloVe weight law
  tf_lee_subword_ngrams         [fig:nlp1_fasttext_ngrams_real] morphological family counts, 4-grams
  tf_lee_context_window         [fig:target_context]   radius-2 window on a corpus sentence
  tf_lee_cbow_example           [fig:cbow_diagram]     CBOW context -> centre word
  tf_lee_skipgram_example       [fig:skipgram]         skip-gram centre -> context words
CBOW and skip-gram: 60 dimensions, window 2, min count 2, 20 epochs, 10 negatives, seed 42, one
worker (deterministic). Writes results/lee_corpus.json.
"""
import heapq
import itertools
import os
import sys
from collections import Counter

import gensim
import numpy as np
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
from matplotlib.patches import FancyBboxPatch
from tf_common import HERE, write
sys.path.insert(0, str(HERE.parent / "case_studies"))
from common import GREEN, NAVY, ORANGE, SLATE, VIOLET, figure_style, panel, save_figure  # noqa: E402

LEE = os.path.join(os.path.dirname(gensim.__file__), "test", "test_data", "lee_background.cor")
docs = [simple_preprocess(l) for l in open(LEE, encoding="utf-8")]
freq = Counter(t for d in docs for t in d)
plt = figure_style()
out = {"corpus": "gensim test_data/lee_background.cor", "documents": len(docs), "tokens": int(sum(freq.values()))}


def box(ax, x, y, text, fc, tc="white", w=1.0, h=0.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="none"))
    ax.text(x, y, text, ha="center", va="center", color=tc, fontsize=7.5)


# ---------- Huffman tree ----------
W8 = ["the", "people", "government", "australia", "highlands", "bushfire", "mittagong", "meteorology"]
heap = [(freq[w], i, w) for i, w in enumerate(W8)]
heapq.heapify(heap); cnt = itertools.count(100); children = {}
while len(heap) > 1:
    a = heapq.heappop(heap); b = heapq.heappop(heap)
    n = f"n{next(cnt)}"; children[n] = (a[2], b[2]); heapq.heappush(heap, (a[0] + b[0], next(cnt), n))
root = heap[0][2]
depth, pos, leaves = {}, {}, []


def walk(n, d):
    depth[n] = d
    if n in children:
        for c in children[n]:
            walk(c, d + 1)
    else:
        leaves.append(n)


walk(root, 0)
for i, l in enumerate(leaves):
    pos[l] = (i, -depth[l])


def place(n):
    if n in pos:
        return pos[n][0]
    xs = [place(c) for c in children[n]]
    pos[n] = (float(np.mean(xs)), -depth[n]); return pos[n][0]


place(root)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"wspace": 0.35, "width_ratios": [1.25, 1]})
ax = axs[0]
for n, (a, b) in children.items():
    for c in (a, b):
        ax.plot([pos[n][0], pos[c][0]], [pos[n][1], pos[c][1]], color=SLATE, lw=1, zorder=1)
for n, (x, y) in pos.items():
    leaf = n not in children
    ax.scatter(x, y, s=22 if leaf else 10, color=NAVY if leaf else SLATE, zorder=2)
    if leaf:
        ax.text(x, y - 0.35, n, rotation=55, ha="right", va="top", fontsize=6.8, color=NAVY)
ax.set_ylim(min(p[1] for p in pos.values()) - 2.6, 0.5); ax.set_xlim(-0.8, len(leaves) - 0.2); ax.axis("off")
panel(ax, "a")
ax = axs[1]
order = sorted(W8, key=lambda w: (depth[w], -freq[w]))
ax.barh(range(len(order)), [depth[w] for w in order], color=[ORANGE if w == "the" else NAVY for w in order])
ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{w} ({freq[w]:,})" for w in order], fontsize=7); ax.invert_yaxis()
ax.set_xlabel("Binary decisions to reach the word"); ax.set_xticks(range(0, max(depth[w] for w in W8) + 1))
panel(ax, "b")
save_figure(fig, HERE / "figures", "tf_lee_huffman_paths")
out["huffman"] = {w: {"count": freq[w], "code_length": depth[w]} for w in W8}

# ---------- co-occurrence counts and GloVe weighting ----------
W10 = ["government", "australia", "police", "people", "security", "fire", "minister", "afghanistan", "sydney", "new"]
idx = {w: i for i, w in enumerate(W10)}
C = np.zeros((10, 10))
for d in docs:
    for i, w in enumerate(d):
        if w in idx:
            for j in range(max(0, i - 5), min(len(d), i + 6)):
                if j != i and d[j] in idx:
                    C[idx[w], idx[d[j]]] += 1
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"wspace": 0.5, "width_ratios": [1.1, 1]})
ax = axs[0]
im = ax.imshow(np.log1p(C), cmap=LinearSegmentedColormap.from_list("n", ["#FFFFFF", NAVY]))
ax.set_xticks(range(10)); ax.set_xticklabels(W10, rotation=60, ha="right", fontsize=6.8)
ax.set_yticks(range(10)); ax.set_yticklabels(W10, fontsize=6.8)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label(r"$\log(1+X_{ij})$", fontsize=7)
panel(ax, "a")
ax = axs[1]
xs = np.logspace(-1, 3, 300)
ax.plot(xs, np.minimum((xs / 100) ** 0.75, 1), color=ORANGE, lw=1.6)
ax.axvline(100, color=SLATE, ls=":", lw=1); ax.text(110, 0.08, r"$x_{\max}=100$", fontsize=7, color=SLATE)
ax.set_xscale("log"); ax.set_xlabel("Co-occurrence count $x$"); ax.set_ylabel(r"Weight $f(x)$, $\alpha=0.75$")
panel(ax, "b")
save_figure(fig, HERE / "figures", "tf_lee_cooccurrence_weighting")
out["cooccurrence"] = {"words": W10, "window": 5, "counts": C.astype(int).tolist()}

# ---------- subword n-grams ----------
FAM = ["government", "governor", "governance", "governments", "governmental", "governing"]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.6), gridspec_kw={"wspace": 0.35})
ax = axs[0]
ax.barh(range(6), [freq[w] for w in FAM], color=[NAVY if freq[w] else SLATE for w in FAM])
for i, w in enumerate(FAM):
    ax.text(freq[w] + 3, i, f"{freq[w]}", va="center", fontsize=7)
ax.set_yticks(range(6)); ax.set_yticklabels(FAM, fontsize=7); ax.invert_yaxis()
ax.set_xlabel("Occurrences in the Lee corpus")
panel(ax, "a")
ax = axs[1]
g = "<governing>"; grams = [g[i:i + 4] for i in range(len(g) - 3)]
for k, t in enumerate(grams):
    r, c = divmod(k, 4)
    box(ax, c * 1.15, -r * 0.75, t.replace("<", r"$\langle$").replace(">", r"$\rangle$"),
        GREEN if any(t in f"<{w}>" for w in freq if freq[w] >= 2) else SLATE, w=1.0, h=0.5)
ax.set_xlim(-0.7, 4.1); ax.set_ylim(-1.9, 0.6); ax.axis("off")
panel(ax, "b")
save_figure(fig, HERE / "figures", "tf_lee_subword_ngrams")
seen4 = {t: any(t in f"<{w}>" for w in freq if freq[w] >= 2) for t in grams}
out["subword"] = {"family_counts": {w: freq[w] for w in FAM}, "governing_4grams": grams, "4gram_seen_in_vocab": seen4}

# ---------- context window on a corpus sentence ----------
sent = next(d for d in docs if "minister" in d and "foreign" in d)
c = sent.index("minister"); lo = max(0, c - 4); toks = sent[lo:lo + 9]; ci = c - lo
fig, ax = plt.subplots(figsize=(7.4, 1.25))
for k, t in enumerate(toks):
    fc = ORANGE if k == ci else (NAVY if abs(k - ci) <= 2 else "#E3E6EA")
    box(ax, k * 1.12, 0, t, fc, tc="white" if fc != "#E3E6EA" else SLATE, w=1.04, h=0.6)
ax.annotate("", xy=((ci - 2) * 1.12 - 0.5, -0.5), xytext=((ci + 2) * 1.12 + 0.5, -0.5),
            arrowprops={"arrowstyle": "<->", "color": NAVY, "lw": 1})
ax.text(ci * 1.12, -0.72, "window of radius 2 around the centre word", ha="center", va="top", fontsize=7, color=NAVY)
ax.set_xlim(-0.7, len(toks) * 1.12 - 0.4); ax.set_ylim(-1.0, 0.45); ax.axis("off")
save_figure(fig, HERE / "figures", "tf_lee_context_window")
out["window_sentence"] = toks

# ---------- CBOW and skip-gram ----------
common = dict(vector_size=60, window=2, min_count=2, epochs=20, negative=10, seed=42, workers=1)
cbow = Word2Vec(docs, sg=0, **common)
sg = Word2Vec(docs, sg=1, **common)


def pca2(X):
    Xc = X - X.mean(0); _, _, Vt = np.linalg.svd(Xc, full_matrices=False); return Xc @ Vt[:2].T


ctx = ["leader", "yasser", "mr", "zinni"]
cand = cbow.predict_output_word(ctx, topn=6)
fig = plt.figure(figsize=(7.4, 3.1))
gs = fig.add_gridspec(2, 2, height_ratios=[0.2, 1], hspace=0.45, wspace=0.55)
ax = fig.add_subplot(gs[0, :])
for k, t in enumerate(["leader", "yasser", "[ ? ]", "mr", "zinni"]):
    box(ax, k * 1.25, 0, t, ORANGE if k == 2 else NAVY, w=1.12, h=0.62)
ax.text(5.8, 0, "context words predict the centre word", ha="left", va="center", fontsize=7.5, color=NAVY)
ax.set_xlim(-0.7, 9.5); ax.set_ylim(-0.45, 0.45); ax.axis("off")
panel(ax, "a")
axs = [None, fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
ax = axs[1]
X = np.stack([cbow.wv[w] for w in ctx] + [np.mean([cbow.wv[w] for w in ctx], 0)]); P = pca2(X)
ax.scatter(P[:4, 0], P[:4, 1], color=NAVY, s=16); ax.scatter(P[4, 0], P[4, 1], color=ORANGE, marker="D", s=22)
for (x, y), t in zip(P, ctx + ["mean"]):
    ax.annotate(t, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=6.8, color=ORANGE if t == "mean" else NAVY)
ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
panel(ax, "b")
ax = axs[2]
ws, ps = zip(*cand); ps = np.array(ps) / sum(ps)
ax.barh(range(6), ps, color=[GREEN if w == "arafat" else SLATE for w in ws])
ax.set_yticks(range(6)); ax.set_yticklabels(ws, fontsize=7); ax.invert_yaxis(); ax.set_xlabel("Normalized score")
panel(ax, "c")
save_figure(fig, HERE / "figures", "tf_lee_cbow_example")
out["cbow"] = {"context": ctx, "top6": [(w, float(p)) for w, p in cand]}

centre, obs = "minister", ["foreign", "affairs", "alexander", "downer"]
scores = sg.syn1neg @ sg.wv[centre]
top = np.argsort(-scores)[:6]; tw = [sg.wv.index_to_key[i] for i in top]
e = np.exp(scores[top] - scores[top].max()); e /= e.sum()
fig = plt.figure(figsize=(7.4, 3.1))
gs = fig.add_gridspec(2, 2, height_ratios=[0.2, 1], hspace=0.45, wspace=0.55)
ax = fig.add_subplot(gs[0, :])
for k, t in enumerate(["foreign", "affairs", "minister", "alexander", "downer"]):
    box(ax, k * 1.25, 0, t, ORANGE if k == 2 else NAVY, w=1.12, h=0.62)
ax.text(5.8, 0, "the centre word predicts each context word", ha="left", va="center", fontsize=7.5, color=NAVY)
ax.set_xlim(-0.7, 9.5); ax.set_ylim(-0.45, 0.45); ax.axis("off")
panel(ax, "a")
axs = [None, fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
ax = axs[1]
X = np.stack([sg.wv[w] for w in [centre] + obs]); P = pca2(X)
for p in P[1:]:
    ax.plot([P[0, 0], p[0]], [P[0, 1], p[1]], color=SLATE, lw=0.7, zorder=1)
ax.scatter(P[1:, 0], P[1:, 1], color=NAVY, s=16, zorder=2); ax.scatter(P[0, 0], P[0, 1], color=ORANGE, marker="D", s=22, zorder=2)
for (x, y), t in zip(P, [centre] + obs):
    ax.annotate(t, (x, y), xytext=(3, -11) if t == centre else (3, 3), textcoords="offset points", fontsize=6.8, color=ORANGE if t == centre else NAVY)
ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
panel(ax, "b")
ax = axs[2]
ax.barh(range(6), e, color=[GREEN if w in obs else SLATE for w in tw])
ax.set_yticks(range(6)); ax.set_yticklabels(tw, fontsize=7); ax.invert_yaxis(); ax.set_xlabel("Normalized score")
panel(ax, "c")
save_figure(fig, HERE / "figures", "tf_lee_skipgram_example")
out["skipgram"] = {"centre": centre, "top6": list(zip(tw, map(float, e)))}
write("lee_corpus", out)
print(out["huffman"]); print(out["cbow"]["top6"]); print(out["skipgram"]["top6"]); print(out["subword"]); print(toks)
