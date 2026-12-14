"""Shared loaders, rankers, and embedding trainers for the Chapter 8 retrieval case studies
(GloVe case study on CISI; semantic scientific-literature retrieval on Cranfield)."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

from common import DATA, SEED

TOKEN = re.compile(r"[a-z][a-z0-9\-]+")


def tokenize(text: str, stop: bool = True):
    toks = TOKEN.findall(text.lower())
    return [t for t in toks if not (stop and t in ENGLISH_STOP_WORDS)]


# ---------------- collections ----------------
def load_cranfield():
    raw = (DATA / "cranfield/cran.all.1400.xml").read_text(errors="ignore")
    docs = {}
    for m in re.finditer(r"<doc>\s*<docno>\s*(\d+)\s*</docno>(.*?)</doc>", raw, re.S):
        body = m.group(2)
        title = re.search(r"<title>(.*?)</title>", body, re.S)
        text = re.search(r"<text>(.*?)</text>", body, re.S)
        docs[m.group(1)] = " ".join(x.group(1) for x in (title, text) if x)
    qraw = (DATA / "cranfield/cran.qry.xml").read_text(errors="ignore")
    queries = {}
    for i, m in enumerate(re.finditer(r"<top>.*?<title>(.*?)</title>.*?</top>", qraw, re.S), start=1):
        queries[str(i)] = " ".join(m.group(1).split())
    qrels = defaultdict(dict)
    for line in (DATA / "cranfield/cranqrel.trec.txt").read_text().split("\n"):
        p = line.split()
        if len(p) == 4 and int(p[3]) > 0 and p[2] in docs:
            qrels[p[0]][p[2]] = 1
    queries = {q: t for q, t in queries.items() if q in qrels}
    return docs, queries, dict(qrels)


def load_cisi():
    d = pd.read_csv(DATA / "cisi/documents.csv")
    q = pd.read_csv(DATA / "cisi/queries.csv")
    g = pd.read_csv(DATA / "cisi/ground_truth.csv")
    docs = {str(r.doc_id): f"{r.title} {r.text}" for r in d.itertuples()}
    qrels = defaultdict(dict)
    for r in g.itertuples():
        if str(r.doc_id) in docs:
            qrels[str(r.query_id)][str(r.doc_id)] = 1
    queries = {str(r.query_id): str(r.text) for r in q.itertuples() if str(r.query_id) in qrels}
    return docs, queries, dict(qrels)


# ---------------- rankers ----------------
class Ranker:
    def score(self, query: str) -> np.ndarray: ...


class TfidfRanker(Ranker):
    def __init__(self, doc_ids, texts):
        self.ids = doc_ids
        self.vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, sublinear_tf=True, lowercase=False)
        self.D = self.vec.fit_transform(texts)

    def score(self, query):
        return (self.D @ self.vec.transform([query]).T).toarray().ravel()


class BM25Ranker(Ranker):
    def __init__(self, doc_ids, texts, k1=1.2, b=0.75):
        self.ids = doc_ids
        self.bm = BM25Okapi([tokenize(t) for t in texts], k1=k1, b=b)

    def score(self, query):
        return np.asarray(self.bm.get_scores(tokenize(query)))


class MeanEmbeddingRanker(Ranker):
    """IDF-weighted mean of word vectors, cosine similarity."""

    def __init__(self, doc_ids, texts, vectors: dict, idf: dict):
        self.ids, self.vecs, self.idf = doc_ids, vectors, idf
        self.dim = len(next(iter(vectors.values())))
        self.D = np.vstack([self.embed(t) for t in texts])

    def embed(self, text):
        toks = [t for t in tokenize(text) if t in self.vecs]
        if not toks:
            return np.zeros(self.dim)
        w = np.array([self.idf.get(t, 1.0) for t in toks])
        v = (np.vstack([self.vecs[t] for t in toks]) * w[:, None]).sum(0) / w.sum()
        return v / (np.linalg.norm(v) + 1e-9)

    def score(self, query):
        return self.D @ self.embed(query)


class FusionRanker(Ranker):
    """Reciprocal-rank fusion (Cormack et al., 2009), k=60."""

    def __init__(self, rankers, k=60):
        self.rankers, self.k = rankers, k

    def score(self, query):
        total = 0
        for r in self.rankers:
            ranks = np.empty(len(r.ids))
            ranks[np.argsort(-r.score(query))] = np.arange(1, len(r.ids) + 1)
            total = total + 1.0 / (self.k + ranks)
        return total


def idf_table(texts):
    N = len(texts)
    df = Counter(t for txt in texts for t in set(tokenize(txt)))
    return {t: float(np.log((N + 1) / (c + 1)) + 1) for t, c in df.items()}


# ---------------- embeddings ----------------
def cooccurrence(sentences, window=10, min_count=2):
    cnt = Counter(t for s in sentences for t in s)
    vocab = [w for w, c in cnt.items() if c >= min_count]
    idx = {w: i for i, w in enumerate(vocab)}
    X = defaultdict(float)
    for s in sentences:
        ids = [idx.get(t, -1) for t in s]
        for i, wi in enumerate(ids):
            if wi < 0:
                continue
            for j in range(max(0, i - window), i):
                wj = ids[j]
                if wj < 0:
                    continue
                inc = 1.0 / (i - j)  # harmonic distance weighting (Pennington et al., 2014)
                X[(wi, wj)] += inc
                X[(wj, wi)] += inc
    return vocab, X


def train_glove(sentences, dim=100, window=10, min_count=2, epochs=50, x_max=100.0, alpha=0.75, lr=0.05, seed=SEED,
                return_fit=False):
    """GloVe weighted least squares J = sum f(X_ij)(w_i.w~_j + b_i + b~_j - log X_ij)^2, AdaGrad.

    With return_fit=True a fourth value is returned: for every nonzero pair, its count X_ij, weight
    f(X_ij) and fitted score w_i.w~_j + b_i + b~_j (used by the theory figure on the GloVe objective)."""
    vocab, X = cooccurrence(sentences, window, min_count)
    V = len(vocab)
    pairs = np.array(list(X.keys()), dtype=np.int64)
    vals = np.array(list(X.values()), dtype=np.float32)
    g = torch.Generator().manual_seed(seed)
    W = ((torch.rand(V, dim, generator=g) - 0.5) / dim).requires_grad_()
    Wc = ((torch.rand(V, dim, generator=g) - 0.5) / dim).requires_grad_()
    b = torch.zeros(V, requires_grad=True)
    bc = torch.zeros(V, requires_grad=True)
    opt = torch.optim.Adagrad([W, Wc, b, bc], lr=lr)
    i_t, j_t = torch.tensor(pairs[:, 0]), torch.tensor(pairs[:, 1])
    x = torch.tensor(vals)
    f = torch.clamp((x / x_max) ** alpha, max=1.0)
    logx = torch.log(x)
    history = []
    for ep in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        tot = 0.0
        for s in range(0, len(perm), 8192):
            k = perm[s:s + 8192]
            pred = (W[i_t[k]] * Wc[j_t[k]]).sum(1) + b[i_t[k]] + bc[j_t[k]]
            loss = (f[k] * (pred - logx[k]) ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        history.append(tot / len(x))
    emb = (W + Wc).detach().numpy()
    out = ({w: emb[i] for i, w in enumerate(vocab)}, history, {"vocab": V, "nonzero_pairs": int(len(x))})
    if return_fit:
        with torch.no_grad():
            score = (W[i_t] * Wc[j_t]).sum(1) + b[i_t] + bc[j_t]
        out = out + ({"count": vals, "weight": f.numpy(), "score": score.numpy()},)
    return out


def evaluate(ranker, doc_ids, queries, qrels, metrics_fn):
    out = {}
    for qid, qtext in queries.items():
        s = ranker.score(qtext)
        ranked = [doc_ids[i] for i in np.argsort(-s, kind="stable")]
        out[qid] = metrics_fn(ranked, qrels[qid])
    return out
