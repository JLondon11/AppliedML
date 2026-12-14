"""Application: Translation from English to French (Tatoeba / ManyThings fra-eng).

Protocol (as specified in the chapter): a seeded 10,000-pair subset with an 80/20 split
(8,000 train / 2,000 test). Each English source sentence appears once in the subset (one
reference per source, the first listed), so no source is shared across partitions.
10% of the training pairs (800) are held out for early stopping.
Systems:
  word lookup  - each English token replaced by its most strongly associated French token
                 (Dice coefficient over training pairs), source order kept (lexical baseline)
  LSTM seq2seq - encoder LSTM -> fixed context (final states) -> decoder LSTM (chapter model)
  LSTM + attention - same, decoder attends over encoder states (Bahdanau-style additive)
Metrics: corpus BLEU-1..4 and chrF (sacreBLEU, 13a tokenization, both lowercased), 95% bootstrap
CIs over test sentences, BLEU by source length, attention weights for test sentences.
Usage: python run.py [--from-checkpoints]   (the flag re-decodes and re-scores from saved weights)
"""
from __future__ import annotations

import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, SEED, environment, seed_everything, write_json  # noqa: E402

HERE = Path(__file__).resolve().parent
PAD, BOS, EOS, UNK = 0, 1, 2, 3
TOK = re.compile(r"[\w']+|[^\w\s]")


def toks(s):
    return TOK.findall(s.lower())


class Vocab:
    def __init__(self, sents, min_count=1):
        c = Counter(t for s in sents for t in s)
        self.itos = ["<pad>", "<s>", "</s>", "<unk>"] + [w for w, n in c.most_common() if n >= min_count]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def enc(self, s):
        return [self.stoi.get(t, UNK) for t in s]


class Seq2Seq(nn.Module):
    def __init__(self, sv, tv, emb=256, hid=512, attention=False):
        super().__init__()
        self.attention = attention
        self.se, self.te = nn.Embedding(sv, emb, padding_idx=0), nn.Embedding(tv, emb, padding_idx=0)
        self.enc = nn.LSTM(emb, hid, batch_first=True)
        self.dec = nn.LSTM(emb + (hid if attention else 0), hid, batch_first=True)
        if attention:
            self.Wa, self.Ua, self.va = nn.Linear(hid, hid, bias=False), nn.Linear(hid, hid), nn.Linear(hid, 1, bias=False)
        self.out = nn.Linear(hid * (2 if attention else 1), tv)
        self.drop = nn.Dropout(0.3)

    def encode(self, src):
        # Pack so the final encoder state is taken at each sentence's last real token, not after padding.
        mask = src != PAD
        packed = nn.utils.rnn.pack_padded_sequence(self.drop(self.se(src)), mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        H, (h, c) = self.enc(packed)
        H, _ = nn.utils.rnn.pad_packed_sequence(H, batch_first=True, total_length=src.size(1))
        return H, (h, c), mask

    def step(self, y, state, H, mask):
        e = self.drop(self.te(y)).unsqueeze(1)
        if self.attention:
            h = state[0][-1]
            score = self.va(torch.tanh(self.Wa(H) + self.Ua(h).unsqueeze(1))).squeeze(-1)
            score = score.masked_fill(~mask, -1e9)
            a = torch.softmax(score, -1)
            ctx = (a.unsqueeze(-1) * H).sum(1)
            o, state = self.dec(torch.cat([e, ctx.unsqueeze(1)], -1), state)
            return self.out(torch.cat([o.squeeze(1), ctx], -1)), state, a
        o, state = self.dec(e, state)
        return self.out(o.squeeze(1)), state, None

    def forward(self, src, tgt_in):
        H, state, mask = self.encode(src)
        logits = []
        for t in range(tgt_in.size(1)):
            lg, state, _ = self.step(tgt_in[:, t], state, H, mask)
            logits.append(lg)
        return torch.stack(logits, 1)

    @torch.no_grad()
    def greedy(self, src, max_len=30):
        H, state, mask = self.encode(src)
        y = torch.full((src.size(0),), BOS, dtype=torch.long)
        outs, atts = [], []
        for _ in range(max_len):
            lg, state, a = self.step(y, state, H, mask)
            y = lg.argmax(-1)
            outs.append(y)
            atts.append(a)
        return torch.stack(outs, 1), (torch.stack(atts, 1) if self.attention else None)


def pad(seqs, add_bos=False, add_eos=False):
    seqs = [([BOS] if add_bos else []) + s + ([EOS] if add_eos else []) for s in seqs]
    L = max(map(len, seqs))
    return torch.tensor([s + [PAD] * (L - len(s)) for s in seqs])


def detok(ids, vocab):
    out = []
    for i in ids:
        if i == EOS:
            break
        out.append(vocab.itos[i])
    s = " ".join(out)
    s = re.sub(r"(\w) - (\w)", r"\1-\2", s)  # rejoin hyphenated words (est-ce, peut-être)
    return re.sub(r" ([.,!?;:])", r"\1", s).replace(" ' ", "'")


def train_model(model, tr_s, tr_t, va_s, va_t, epochs=15, bs=64):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss(ignore_index=PAD)
    g = torch.Generator().manual_seed(SEED)
    hist, best = [], (math.inf, None, 0)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_s), generator=g).tolist()
        tot, n = 0.0, 0
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            src, tgt = pad([tr_s[i] for i in b]), pad([tr_t[i] for i in b], add_bos=True, add_eos=True)
            logits = model(src, tgt[:, :-1])
            loss = lossf(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item() * len(b); n += len(b)
        model.eval()
        with torch.no_grad():
            vl = []
            for s in range(0, len(va_s), 256):
                src, tgt = pad(va_s[s:s + 256]), pad(va_t[s:s + 256], add_bos=True, add_eos=True)
                lg = model(src, tgt[:, :-1])
                vl.append(lossf(lg.reshape(-1, lg.size(-1)), tgt[:, 1:].reshape(-1)).item())
        v = float(np.mean(vl))
        hist.append({"epoch": ep, "train_loss": tot / n, "valid_loss": v})
        print(hist[-1], flush=True)
        if v < best[0]:
            best = (v, {k: t.clone() for k, t in model.state_dict().items()}, ep)
        elif ep - best[2] >= 3:
            break
    model.load_state_dict(best[1])
    return hist, best[2]


def main():
    seed_everything()
    torch.set_num_threads(2)
    rows = [l.split("\t")[:2] for l in (DATA / "tatoeba_fra_eng/data/fra.txt").read_text(encoding="utf-8").split("\n") if "\t" in l]
    first = {}
    for en, fr in rows:
        first.setdefault(en, fr)
    pairs = sorted(first.items())
    rng = np.random.default_rng(SEED)
    sel = rng.choice(len(pairs), 10000, replace=False)
    sub = [pairs[i] for i in sel]
    train, test = sub[:8000], sub[8000:]
    fit, val = train[:7200], train[7200:]
    S = lambda P: [toks(e) for e, _ in P]
    T = lambda P: [toks(f) for _, f in P]
    sv, tv = Vocab(S(fit)), Vocab(T(fit))
    enc = lambda V, X: [V.enc(x) for x in X]

    # Dice-coefficient word lookup baseline
    cs, ct, cst = Counter(), Counter(), Counter()
    for e, f in zip(S(fit), T(fit)):
        se, sf = set(e), set(f)
        cs.update(se); ct.update(sf); cst.update((a, b) for a in se for b in sf)
    best_tr = defaultdict(lambda: ("", 0.0))
    for (a, b), n in sorted(cst.items()):  # sorted: ties go to the alphabetically first French word, independent of hash seed
        d = 2 * n / (cs[a] + ct[b])
        if d > best_tr[a][1]:
            best_tr[a] = (b, d)
    refs = [f for _, f in test]
    hyps = {"Word lookup": [re.sub(r" ([.,!?;:])", r"\1", " ".join(best_tr[w][0] if w in best_tr else w for w in toks(e))) for e, _ in test]}

    histories, attn_dump = {}, None
    for name, att in (("LSTM seq2seq", False), ("LSTM + attention", True)):
        seed_everything()
        model = Seq2Seq(len(sv.itos), len(tv.itos), attention=att)
        ckpt = HERE / f"results/checkpoint_{'attention' if att else 'fixed_context'}.pt"
        if "--from-checkpoints" in sys.argv and ckpt.exists():
            saved = torch.load(ckpt)  # weights written by an earlier full run of this script
            model.load_state_dict(saved["state_dict"]); hist, best_ep = saved["history"], saved["best_epoch"]
        else:
            hist, best_ep = train_model(model, enc(sv, S(fit)), enc(tv, T(fit)), enc(sv, S(val)), enc(tv, T(val)))
        histories[name] = {"history": hist, "best_epoch": best_ep}
        model.eval()
        out, src_test = [], enc(sv, S(test))
        atts = []
        for s in range(0, len(src_test), 256):
            ids, a = model.greedy(pad(src_test[s:s + 256]))
            out += [detok(r.tolist(), tv) for r in ids]
            if att:
                atts += [a[i].numpy() for i in range(len(ids))]
        hyps[name] = out
        if att:
            attn_dump = atts
        # Persist outputs before scoring so a scoring error never discards a training run.
        (HERE / "results").mkdir(exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "history": hist, "best_epoch": best_ep},
                   HERE / f"results/checkpoint_{'attention' if att else 'fixed_context'}.pt")
        pd.DataFrame({"source": [e for e, _ in test], "reference": refs, name: out}).to_csv(
            HERE / f"results/hypotheses_{'attention' if att else 'fixed_context'}.csv", index=False)

    def corpus_scores(h):
        res = {}
        for n in (1, 2, 3, 4):
            res[f"BLEU-{n}"] = sacrebleu.BLEU(lowercase=True, max_ngram_order=n).corpus_score(h, [refs]).score
        res["chrF"] = sacrebleu.CHRF(lowercase=True).corpus_score(h, [refs]).score
        return res

    _b = sacrebleu.BLEU(lowercase=True)
    _b.corpus_score(hyps["Word lookup"], [refs])
    bleu_signature = str(_b.get_signature())
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, len(refs), len(refs)) for _ in range(500)]
    metrics = {}
    lens = np.array([len(toks(e)) for e, _ in test])
    buckets = [("1-4", 1, 4), ("5-6", 5, 6), ("7-8", 7, 8), ("9+", 9, 99)]
    for name, h in hyps.items():
        m = corpus_scores(h)
        bl = [sacrebleu.corpus_bleu([h[i] for i in b], [[refs[i] for i in b]], lowercase=True).score for b in boots]
        m["BLEU-4_ci95"] = [float(np.quantile(bl, 0.025)), float(np.quantile(bl, 0.975))]
        m["BLEU-4_by_source_length"] = {lab: {"n": int(((lens >= lo) & (lens <= hi)).sum()),
                                              "bleu": sacrebleu.corpus_bleu([h[i] for i in np.where((lens >= lo) & (lens <= hi))[0]],
                                                                            [[refs[i] for i in np.where((lens >= lo) & (lens <= hi))[0]]], lowercase=True).score}
                                        for lab, lo, hi in buckets}
        metrics[name] = m
        print(name, {k: round(v, 2) for k, v in m.items() if isinstance(v, float)})

    (HERE / "results").mkdir(exist_ok=True)
    df = pd.DataFrame({"source": [e for e, _ in test], "reference": refs, "source_tokens": lens, **hyps})
    df.to_csv(HERE / "results/test_translations.csv", index=False)
    rows = [{"model": n, **r} for n, v in histories.items() for r in v["history"]]
    pd.DataFrame(rows).to_csv(HERE / "results/training_history.csv", index=False)
    import json
    with open(HERE / "results/test_attention.jsonl", "w") as f:
        for i, a in enumerate(attn_dump[:200]):
            hyp_len = len(toks(hyps["LSTM + attention"][i])) + 1
            f.write(json.dumps({"i": i, "src": toks(test[i][0]), "hyp": toks(hyps["LSTM + attention"][i]),
                                "attention": a[:hyp_len, :len(toks(test[i][0]))].round(4).tolist()}) + "\n")
    write_json(HERE / "results/metrics.json", {
        "dataset": "Tatoeba English-French (ManyThings fra.txt), one reference per unique English source",
        "sizes": {"unique_sources_available": len(pairs), "subset": 10000, "train_fit": len(fit), "train_early_stopping": len(val), "test": len(test),
                  "src_vocab": len(sv.itos), "tgt_vocab": len(tv.itos)},
        "model": {"emb": 256, "hidden": 512, "dropout": 0.3, "optimizer": "Adam 1e-3", "batch": 64, "max_epochs": 15, "patience": 3, "decoding": "greedy, max 30"},
        "training": {k: v["best_epoch"] for k, v in histories.items()},
        "metrics": metrics, "sacrebleu_signature": bleu_signature, "environment": environment(),
    })


if __name__ == "__main__":
    main()
