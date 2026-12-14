"""Application: Movie Review Sentiment Analysis Using BERT (IMDb Large Movie Review Dataset).

Data: stanfordnlp/imdb (Maas et al., 2011), official 25,000 train / 25,000 test split
(HF dataset revision e6281661ce1c48d982bc483cf8a173c1bbeb5d31).

Two protocols, both evaluated on official test reviews only:
  Full-data reference  TF-IDF(1-2 gram)+LR and mean-Word2Vec+LR trained on all 25,000
                       training reviews, evaluated on all 25,000 test reviews.
  Matched budget       all three models trained on the same 4,000 training reviews
                       (validation: 1,000 further training reviews) and evaluated on the
                       same 2,000 test reviews (seeded stratified samples):
                       TF-IDF+LR, mean-Word2Vec+LR, and pretrained BERT-mini
                       (google/bert_uncased_L-4_H-256_A-4, rev 387825ce, 11M params)
                       fine-tuned for 3 epochs, max length 256, best epoch by validation loss.
CPU-only constraint: full BERT-base fine-tuning on 25,000 reviews was not run.
Outputs: per-review probabilities, accuracy/macro-F1 with bootstrap CIs, expected
calibration error, confusion matrix, accuracy stratified by review length and negation.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, SEED, bootstrap_ci, environment, seed_everything, write_json  # noqa: E402

HERE = Path(__file__).resolve().parent
BERT = "google/bert_uncased_L-4_H-256_A-4"
BERT_REV = "387825ce42dbb39b87911cdf8e383ee3b25184f8"
NEG = re.compile(r"\b(not|no|never|n't|nothing|neither|nor|hardly)\b", re.I)


def clean(t):
    return re.sub(r"<br\s*/?>", " ", t)


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    conf = np.maximum(p, 1 - p)
    pred = (p >= 0.5).astype(int)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def w2v_features(model, texts):
    out = np.zeros((len(texts), model.vector_size), dtype=np.float32)
    for i, t in enumerate(texts):
        toks = [w for w in re.findall(r"[a-z']+", t.lower()) if w in model.wv.key_to_index]
        if toks:
            out[i] = model.wv[toks].mean(0)
    return out


def fit_tfidf(tr_text, tr_y):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)
    clf = LogisticRegression(C=4.0, max_iter=3000).fit(vec.fit_transform(tr_text), tr_y)
    return lambda x: clf.predict_proba(vec.transform(x))[:, 1]


def fit_w2v(tr_text, tr_y):
    sents = [re.findall(r"[a-z']+", t.lower()) for t in tr_text]
    w2v = Word2Vec(sents, vector_size=100, window=5, min_count=2, sg=1, epochs=10, workers=2, seed=SEED)
    clf = LogisticRegression(C=1.0, max_iter=3000).fit(w2v_features(w2v, tr_text), tr_y)
    return lambda x: clf.predict_proba(w2v_features(w2v, x))[:, 1]


def fine_tune_bert(tr, va, te):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BERT, revision=BERT_REV)
    model = AutoModelForSequenceClassification.from_pretrained(BERT, revision=BERT_REV, num_labels=2)

    def enc(df):
        e = tok(list(df.text), truncation=True, max_length=256, padding="max_length", return_tensors="pt")
        return e["input_ids"], e["attention_mask"], torch.tensor(df.label.values)

    Xtr, Xva, Xte = enc(tr), enc(va), enc(te)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    steps = 3 * int(np.ceil(len(tr) / 16))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, (steps - s) / steps))
    g = torch.Generator().manual_seed(SEED)

    def predict(X):
        model.eval()
        ps = []
        with torch.no_grad():
            for s in range(0, len(X[0]), 64):
                ps.append(torch.softmax(model(input_ids=X[0][s:s + 64], attention_mask=X[1][s:s + 64]).logits, -1)[:, 1])
        return torch.cat(ps).numpy()

    hist, best = [], (np.inf, None)
    for ep in range(1, 4):
        model.train()
        perm = torch.randperm(len(tr), generator=g)
        tot, t0 = 0.0, time.time()
        for s in range(0, len(perm), 16):
            b = perm[s:s + 16]
            out = model(input_ids=Xtr[0][b], attention_mask=Xtr[1][b], labels=Xtr[2][b])
            opt.zero_grad(); out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += out.loss.item() * len(b)
        pv = predict(Xva)
        vloss = float(-np.mean(va.label.values * np.log(pv + 1e-9) + (1 - va.label.values) * np.log(1 - pv + 1e-9)))
        hist.append({"epoch": ep, "train_loss": tot / len(tr), "valid_loss": vloss, "valid_acc": float(accuracy_score(va.label, pv >= 0.5)),
                     "seconds": time.time() - t0})
        print(hist[-1])
        if vloss < best[0]:
            best = (vloss, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    return predict(Xte), hist


def summarize(y, p, extra=None):
    yhat = (p >= 0.5).astype(int)
    n = len(y)
    out = {"n": n, "accuracy": accuracy_score(y, yhat), "accuracy_ci95": bootstrap_ci(lambda i: accuracy_score(y[i], yhat[i]), n=n, reps=1000),
           "macro_f1": f1_score(y, yhat, average="macro"), "ece_10bin": ece(y, p),
           "confusion_matrix[[tn,fp],[fn,tp]]": confusion_matrix(y, yhat).tolist()}
    return {**out, **(extra or {})}


def main():
    seed_everything()
    torch.set_num_threads(2)
    train = pd.read_parquet(DATA / "imdb/train.parquet")
    test = pd.read_parquet(DATA / "imdb/test.parquet")
    train["text"], test["text"] = train.text.map(clean), test.text.map(clean)
    full = {}
    for name, fitter in (("TF-IDF + LR", fit_tfidf), ("Word2Vec mean + LR", fit_w2v)):
        f = fitter(train.text, train.label.values)
        full[name] = summarize(test.label.values, f(test.text))
        print("full", name, round(full[name]["accuracy"], 4))

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(train))
    pos, neg = idx[train.label.values[idx] == 1], idx[train.label.values[idx] == 0]
    tr = train.iloc[np.concatenate([pos[:2000], neg[:2000]])].reset_index(drop=True)
    va = train.iloc[np.concatenate([pos[2000:2500], neg[2000:2500]])].reset_index(drop=True)
    tidx = rng.permutation(len(test))
    tpos, tneg = tidx[test.label.values[tidx] == 1], tidx[test.label.values[tidx] == 0]
    te = test.iloc[np.concatenate([tpos[:1000], tneg[:1000]])].reset_index(drop=True)
    y = te.label.values
    probs = {}
    for name, fitter in (("TF-IDF + LR", fit_tfidf), ("Word2Vec mean + LR", fit_w2v)):
        probs[name] = fitter(tr.text, tr.label.values)(te.text)
    probs["BERT-mini fine-tuned"], hist = fine_tune_bert(tr, va, te)

    words = te.text.str.split().str.len().values
    has_neg = te.text.str.contains(NEG).values
    q = np.quantile(words, [1 / 3, 2 / 3])
    length_bin = np.where(words <= q[0], "short", np.where(words <= q[1], "medium", "long"))
    matched = {}
    for name, p in probs.items():
        correct = ((p >= 0.5).astype(int) == y)
        strata = {f"length_{b}": float(correct[length_bin == b].mean()) for b in ("short", "medium", "long")}
        strata.update({"negation_present": float(correct[has_neg].mean()), "negation_absent": float(correct[~has_neg].mean())})
        matched[name] = summarize(y, p, {"accuracy_by_stratum": strata})
        print("matched", name, round(matched[name]["accuracy"], 4), round(matched[name]["ece_10bin"], 4))
    from common import paired_bootstrap_p
    cb, ct = ((probs["BERT-mini fine-tuned"] >= .5) == y).astype(float), ((probs["TF-IDF + LR"] >= .5) == y).astype(float)
    out = te[["label"]].copy()
    out["n_words"], out["negation"], out["length_bin"] = words, has_neg, length_bin
    for name, p in probs.items():
        out[name] = p
    (HERE / "results").mkdir(exist_ok=True)
    out.to_csv(HERE / "results/matched_test_probabilities.csv", index=False)
    pd.DataFrame(hist).to_csv(HERE / "results/bert_training_history.csv", index=False)
    write_json(HERE / "results/metrics.json", {
        "dataset": "stanfordnlp/imdb rev e6281661ce1c48d982bc483cf8a173c1bbeb5d31 (25,000 train / 25,000 test)",
        "full_data_reference": full,
        "matched_budget": {"train": len(tr), "valid": len(va), "test": len(te), "length_tertile_cutpoints_words": q.tolist(),
                           "results": matched,
                           "bert_minus_tfidf_accuracy": {"diff": float(cb.mean() - ct.mean()), "p_paired_bootstrap": paired_bootstrap_p(cb, ct)}},
        "bert": {"model": BERT, "revision": BERT_REV, "max_length": 256, "epochs": 3, "batch": 16, "lr": 5e-5, "warmup": 0.1},
        "environment": environment(),
    })


if __name__ == "__main__":
    main()
