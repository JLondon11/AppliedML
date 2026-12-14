"""Application: Prediction of the Dow Jones with News (Chapter 8, NLP Part I).

Real-data experiment on the Kaggle "Daily News for Stock Market Prediction" dataset
(Reddit WorldNews top-25 headlines per trading day, DJIA up/flat (1) vs down (0)).

Protocol (chronological, no shuffling):
  train 2008-08-08 .. 2013-12-31   (model fitting)
  valid 2014-01-02 .. 2014-12-31   (model / epoch selection only)
  test  2015-01-02 .. 2016-07-01   (untouched; official Kaggle test period)
Models: majority-class, label persistence (yesterday's label), TF-IDF(1-2gram)+LR,
and the chapter's two-branch CNN-LSTM with Word2Vec embeddings trained on the
training headlines only (pretrained GloVe is not used).
Uncertainty: moving-block bootstrap (block = 10 trading days) on the test period.

Run:  python run.py            (writes results/ and figures/)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, SEED, environment, seed_everything, write_json  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def clean(h) -> str:
    if not isinstance(h, str):
        return ""
    h = re.sub(r"^b['\"]", "", h).rstrip("'\"")
    h = h.lower()
    h = re.sub(r"https?://\S+", " ", h)
    h = re.sub(r"[^a-z0-9\s']", " ", h)
    return " ".join(h.split())


def block_bootstrap(fn, n, block=10, reps=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    stats = []
    for _ in range(reps):
        starts = rng.integers(0, n - block + 1, nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        stats.append(fn(idx))
    return [float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))]


class CNNLSTM(nn.Module):
    """Two convolutional branches (kernel 3 and 5) followed by an LSTM, as in the chapter listing."""

    def __init__(self, emb: np.ndarray, filters=32, hidden=64, dropout=0.5):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb, dtype=torch.float32), freeze=False, padding_idx=0)
        d = emb.shape[1]
        self.branches = nn.ModuleList()
        for k in (3, 5):
            self.branches.append(nn.ModuleDict({
                "conv": nn.Conv1d(d, filters, k, padding=k // 2),
                "lstm": nn.LSTM(filters, hidden, batch_first=True),
            }))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        e = self.drop(self.emb(x)).transpose(1, 2)
        feats = []
        for b in self.branches:
            h = torch.relu(b["conv"](e)).transpose(1, 2)
            _, (hn, _) = b["lstm"](self.drop(h))
            feats.append(hn[-1])
        return self.out(self.drop(torch.cat(feats, 1))).squeeze(1)


def main():
    seed_everything()
    df = pd.read_csv(DATA / "djia_news/dataset/Combined_News_DJIA.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    tops = [f"Top{i}" for i in range(1, 26)]
    df["text"] = df[tops].apply(lambda r: " ".join(clean(h) for h in r), axis=1)
    tr = df[df.Date <= "2013-12-31"]
    va = df[(df.Date >= "2014-01-01") & (df.Date <= "2014-12-31")]
    te = df[df.Date >= "2015-01-01"]
    assert len(tr) + len(va) + len(te) == len(df) == 1989
    y_tr, y_va, y_te = tr.Label.values, va.Label.values, te.Label.values

    preds = {}
    # Majority class from training labels
    maj = int(round(y_tr.mean()))
    preds["Majority class"] = np.full(len(te), float(maj))
    # Persistence: yesterday's realized label (previous row in chronological order)
    prev = df.Label.shift(1).values
    preds["Label persistence"] = prev[te.index].astype(float)

    # TF-IDF + logistic regression; C selected on validation AUC
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True)
    Xtr, Xva, Xte = vec.fit_transform(tr.text), vec.transform(va.text), vec.transform(te.text)
    best = None
    for C in (0.01, 0.1, 1.0, 10.0):
        lr = LogisticRegression(C=C, max_iter=2000).fit(Xtr, y_tr)
        auc = roc_auc_score(y_va, lr.predict_proba(Xva)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, C)
    lr = LogisticRegression(C=best[1], max_iter=2000).fit(Xtr, y_tr)
    preds["TF-IDF + LR"] = lr.predict_proba(Xte)[:, 1]
    tfidf_cfg = {"C": best[1], "valid_auc": best[0], "vocab": len(vec.vocabulary_)}

    # CNN-LSTM with Word2Vec trained on training headlines only
    sents = [t.split() for t in tr.text]
    w2v = Word2Vec(sents, vector_size=100, window=5, min_count=3, workers=1, seed=SEED, epochs=10)
    vocab = {w: i + 2 for i, w in enumerate(w2v.wv.index_to_key)}  # 0 pad, 1 unk
    emb = np.zeros((len(vocab) + 2, 100), dtype=np.float32)
    emb[1] = np.random.default_rng(SEED).normal(0, 0.1, 100)
    for w, i in vocab.items():
        emb[i] = w2v.wv[w]
    L = 400

    def encode(texts):
        X = np.zeros((len(texts), L), dtype=np.int64)
        for r, t in enumerate(texts):
            ids = [vocab.get(w, 1) for w in t.split()][:L]
            X[r, :len(ids)] = ids
        return torch.tensor(X)

    Ttr, Tva, Tte = encode(tr.text), encode(va.text), encode(te.text)
    model = CNNLSTM(emb)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss()
    ytr_t = torch.tensor(y_tr, dtype=torch.float32)
    history, best_state, best_auc = [], None, -1
    g = torch.Generator().manual_seed(SEED)
    for epoch in range(1, 13):
        model.train()
        perm = torch.randperm(len(Ttr), generator=g)
        tot = 0.0
        for s in range(0, len(perm), 32):
            b = perm[s:s + 32]
            opt.zero_grad()
            loss = lossf(model(Ttr[b]), ytr_t[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            pva = torch.sigmoid(model(Tva)).numpy()
            vloss = float(lossf(torch.logit(torch.tensor(pva).clamp(1e-6, 1 - 1e-6)), torch.tensor(y_va, dtype=torch.float32)))
        vauc = roc_auc_score(y_va, pva)
        history.append({"epoch": epoch, "train_loss": tot / len(Ttr), "valid_loss": vloss, "valid_auc": vauc})
        if vauc > best_auc:
            best_auc, best_state = vauc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds["CNN-LSTM"] = torch.sigmoid(model(Tte)).numpy()

    # Metrics with moving-block bootstrap CIs
    n = len(te)
    metrics = {}
    for name, p in preds.items():
        yhat = (p >= 0.5).astype(int)
        m = {"accuracy": accuracy_score(y_te, yhat),
             "accuracy_ci95": block_bootstrap(lambda i: accuracy_score(y_te[i], yhat[i]), n)}
        if len(np.unique(p)) > 2:
            m["auc"] = roc_auc_score(y_te, p)
            m["auc_ci95"] = block_bootstrap(lambda i: roc_auc_score(y_te[i], p[i]) if len(set(y_te[i])) > 1 else 0.5, n)
        metrics[name] = m
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})

    RES.mkdir(exist_ok=True)
    out = te[["Date", "Label"]].copy()
    for name, p in preds.items():
        out[name] = p
    out.to_csv(RES / "test_predictions.csv", index=False)
    pd.DataFrame(history).to_csv(RES / "cnn_lstm_training_history.csv", index=False)
    write_json(RES / "metrics.json", {
        "dataset": "Kaggle Daily News for Stock Market Prediction (Combined_News_DJIA.csv)",
        "split_sizes": {"train": len(tr), "valid": len(va), "test": len(te)},
        "test_positive_rate": float(y_te.mean()),
        "tfidf_selection": tfidf_cfg,
        "cnn_lstm_best_valid_auc": best_auc,
        "metrics": metrics,
        "bootstrap": "moving block, block=10 trading days, 2000 reps",
        "environment": environment(),
    })


if __name__ == "__main__":
    main()
