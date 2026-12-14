"""Sentiment analysis worked application: bidirectional LSTM classifier (UCI Sentiment Labelled Sentences).

Data: Kotzias et al. (KDD 2015) "From Group to Individual Labels using Deep Features",
UCI Sentiment Labelled Sentences: 1,000 IMDb, 1,000 Yelp, 1,000 Amazon review sentences,
balanced binary labels. Protocols:
  in-domain      stratified 70/15/15 train/valid/test over all 3,000 sentences (seeded)
  cross-domain   leave-one-source-out: train on two sources (85/15 train/valid), test on the third
Models: TF-IDF(1-2 gram)+LR; BiLSTM (embedding 100, hidden 64 per direction, sequences packed
so that neither direction reads padding, mean pooling over valid positions, dropout 0.5), early stopping on validation loss; 3 seeds for
the BiLSTM (mean and SD reported). Interpretability: occlusion attribution (change in
P(positive) when each token is replaced by <unk>) for test sentences.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, SEED, bootstrap_ci, environment, seed_everything, write_json  # noqa: E402

HERE = Path(__file__).resolve().parent
TOK = re.compile(r"[a-z0-9']+|[!?]")


def load():
    rows = []
    for src, fn in (("IMDb", "imdb_labelled.txt"), ("Yelp", "yelp_labelled.txt"), ("Amazon", "amazon_cells_labelled.txt")):
        for line in (DATA / "uci_sentiment/data" / fn).read_text(encoding="utf-8", errors="ignore").splitlines():
            if "\t" in line:
                t, y = line.rsplit("\t", 1)
                if y.strip() in ("0", "1"):
                    rows.append({"source": src, "text": t.strip(), "label": int(y)})
    return pd.DataFrame(rows)


POOLING = ("packed_masked", "padded_masked", "padded_unmasked")


class BiLSTM(nn.Module):
    """pooling: packed_masked (default; sequences packed so neither direction reads padding, mean over
    valid positions), padded_masked (LSTM runs over the padding, mean over valid positions only) or
    padded_unmasked (LSTM runs over the padding, mean over all positions). The last two exist only for
    masking_experiment.py."""
    def __init__(self, V, emb=100, hid=64, pooling="packed_masked"):
        super().__init__()
        assert pooling in POOLING
        self.pooling = pooling
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(2 * hid, 1)

    def forward(self, x):
        mask = (x != 0).float().unsqueeze(-1)
        e = self.drop(self.emb(x))
        if self.pooling == "packed_masked":
            lengths = mask.squeeze(-1).sum(1).clamp(min=1).long().cpu()
            packed = nn.utils.rnn.pack_padded_sequence(e, lengths, batch_first=True, enforce_sorted=False)
            H, _ = self.lstm(packed)
            H, _ = nn.utils.rnn.pad_packed_sequence(H, batch_first=True, total_length=x.size(1))
        else:
            H, _ = self.lstm(e)
        if self.pooling == "padded_unmasked":
            pooled = H.mean(1)
        else:
            pooled = (H * mask).sum(1) / mask.sum(1).clamp(min=1)  # masked mean over valid positions
        return self.out(self.drop(pooled)).squeeze(-1)


def encode(texts, stoi, L=40):
    X = np.zeros((len(texts), L), dtype=np.int64)
    for i, t in enumerate(texts):
        ids = [stoi.get(w, 1) for w in TOK.findall(t.lower())][:L]
        X[i, :len(ids)] = ids
    return torch.tensor(X)


def train_bilstm(tr, va, seed, pooling="packed_masked"):
    torch.manual_seed(seed)
    c = Counter(w for t in tr.text for w in TOK.findall(t.lower()))
    stoi = {w: i + 2 for i, w in enumerate([w for w, n in c.items() if n >= 1])}
    model = BiLSTM(len(stoi) + 2, pooling=pooling)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    lossf = nn.BCEWithLogitsLoss()
    Xtr, ytr = encode(tr.text, stoi), torch.tensor(tr.label.values, dtype=torch.float32)
    Xva, yva = encode(va.text, stoi), torch.tensor(va.label.values, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    best, hist = (np.inf, None), []
    for ep in range(1, 31):
        model.train()
        for b in torch.randperm(len(Xtr), generator=g).split(32):
            opt.zero_grad(); lossf(model(Xtr[b]), ytr[b]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xva), yva).item()
        hist.append({"epoch": ep, "valid_loss": vl})
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in model.state_dict().items()}, ep)
        elif ep - best[2] >= 5:
            break
    model.load_state_dict(best[1]); model.eval()

    def predict(texts):
        with torch.no_grad():
            return torch.sigmoid(model(encode(texts, stoi))).numpy()
    return predict, model, stoi, best[2]


def tfidf_predict(tr, te):
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    clf = LogisticRegression(C=5.0, max_iter=2000).fit(v.fit_transform(tr.text), tr.label)
    return clf.predict_proba(v.transform(te.text))[:, 1]


def score(y, p):
    yhat = (p >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, yhat), "auc": roc_auc_score(y, p),
            "accuracy_ci95": bootstrap_ci(lambda i: accuracy_score(y[i], yhat[i]), n=len(y), reps=1000)}


def main():
    seed_everything()
    torch.set_num_threads(2)
    df = load()
    assert len(df) == 3000, len(df)
    strat = df.source + df.label.astype(str)
    tr, rest = train_test_split(df, test_size=0.30, stratify=strat, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=strat.loc[rest.index], random_state=SEED)
    y = te.label.values
    res = {"in_domain": {"sizes": [len(tr), len(va), len(te)], "TF-IDF + LR": score(y, tfidf_predict(tr, te))}}
    seeds, runs = [SEED, SEED + 1, SEED + 2], []
    for s in seeds:
        pred, model, stoi, ep = train_bilstm(tr, va, s)
        p = pred(te.text)
        runs.append({**score(y, p), "best_epoch": ep, "seed": s})
        if s == SEED:
            keep = (pred, model, stoi, p)
    res["in_domain"]["BiLSTM"] = {"runs": runs, "accuracy_mean": float(np.mean([r["accuracy"] for r in runs])),
                                  "accuracy_sd": float(np.std([r["accuracy"] for r in runs], ddof=1))}
    print("in-domain", res["in_domain"]["TF-IDF + LR"]["accuracy"], res["in_domain"]["BiLSTM"]["accuracy_mean"])

    res["leave_one_source_out"] = {}
    for held in ("IMDb", "Yelp", "Amazon"):
        src = df[df.source != held]
        a, b = train_test_split(src, test_size=0.15, stratify=src.source + src.label.astype(str), random_state=SEED)
        tgt = df[df.source == held]
        accs = [accuracy_score(tgt.label, train_bilstm(a, b, s)[0](tgt.text) >= 0.5) for s in seeds]
        res["leave_one_source_out"][held] = {"n_test": len(tgt), "TF-IDF + LR": accuracy_score(tgt.label, tfidf_predict(a, tgt) >= 0.5),
                                             "BiLSTM_mean": float(np.mean(accs)), "BiLSTM_sd": float(np.std(accs, ddof=1))}
        print(held, res["leave_one_source_out"][held])

    pred, model, stoi, p_te = keep
    out = te[["source", "text", "label"]].copy()
    out["p_positive_bilstm_seed1729"] = p_te
    (HERE / "results").mkdir(exist_ok=True)
    out.to_csv(HERE / "results/in_domain_test_predictions.csv", index=False)
    with open(HERE / "results/occlusion_attributions.jsonl", "w") as f:
        for _, r in te.iterrows():
            words = TOK.findall(r.text.lower())[:40]
            base = float(pred([" ".join(words)])[0])
            deltas = [base - float(pred([" ".join(words[:i] + ["<unkocc>"] + words[i + 1:])])[0]) for i in range(len(words))]
            f.write(json.dumps({"text": r.text, "source": r.source, "label": int(r.label), "p_positive": base, "tokens": words, "occlusion_delta": deltas}) + "\n")
    write_json(HERE / "results/metrics.json", {
        "dataset": "UCI Sentiment Labelled Sentences (Kotzias et al., 2015): IMDb, Yelp, Amazon, 1,000 each",
        "model": {"embedding": 100, "hidden_per_direction": 64, "pooling": "masked mean over packed sequences", "dropout": 0.5, "optimizer": "Adam 2e-3",
                  "batch": 32, "max_epochs": 30, "patience": 5, "max_len": 40, "seeds": seeds},
        "results": res, "environment": environment(),
    })


if __name__ == "__main__":
    main()
