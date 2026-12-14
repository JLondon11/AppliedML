"""Shared biomedical corpus loaders, CRF features, and span metrics for Chapter 8 case studies."""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from common import DATA

TOK = re.compile(r"\w+|[^\w\s]")


# ---------------- NCBI Disease (CoNLL, official splits) ----------------
def load_ncbi(split: str):
    sents, cur = [], []
    for line in (DATA / f"ncbi_disease/conll/{split}.tsv").read_text().split("\n"):
        if not line.strip():
            if cur:
                sents.append(cur)
                cur = []
            continue
        tok, tag = line.split("\t")[:2]
        cur.append((tok, tag))
    if cur:
        sents.append(cur)
    return sents


# ---------------- BioCreative V CDR (PubTator) ----------------
def load_cdr(split: str):
    path = {"train": "original-data/train/CDR_TrainingSet.PubTator.PubTator.txt",
            "devel": "original-data/devel/CDR_DevelopmentSet.PubTator.txt"}[split]
    docs = []
    for block in (DATA / "bc5cdr" / path).read_text().strip().split("\n\n"):
        lines = block.strip().split("\n")
        pmid = lines[0].split("|")[0]
        title = lines[0].split("|t|", 1)[1]
        abstract = lines[1].split("|a|", 1)[1]
        text = title + " " + abstract
        ents, rels = [], []
        for ln in lines[2:]:
            p = ln.split("\t")
            if len(p) >= 6 and p[1].isdigit():
                for mesh in p[5].split("|"):
                    ents.append({"start": int(p[1]), "end": int(p[2]), "text": p[3], "type": p[4], "mesh": mesh})
            elif len(p) >= 4 and p[1] == "CID":
                rels.append((p[2], p[3]))
        # de-duplicate composite-mention expansions for span evaluation
        seen, uniq = set(), []
        for e in ents:
            k = (e["start"], e["end"], e["type"])
            if k not in seen:
                seen.add(k)
                uniq.append(e)
        docs.append({"pmid": pmid, "text": text, "entities": ents, "spans": uniq, "relations": rels})
    return docs


def sentence_spans(text: str):
    out, start = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text):
        out.append((start, m.start()))
        start = m.end()
    out.append((start, len(text)))
    return out


def doc_to_bio(doc):
    """Tokenize a CDR document by sentence with character offsets and BIO labels per type."""
    sents = []
    for s0, s1 in sentence_spans(doc["text"]):
        toks = [(m.group(0), s0 + m.start(), s0 + m.end()) for m in TOK.finditer(doc["text"][s0:s1])]
        tags = ["O"] * len(toks)
        for e in doc["spans"]:
            inside = [i for i, (_, a, b) in enumerate(toks) if a >= e["start"] and b <= e["end"]]
            for j, i in enumerate(inside):
                tags[i] = ("B-" if j == 0 else "I-") + e["type"]
        if toks:
            sents.append({"tokens": toks, "tags": tags})
    return sents


# ---------------- CRF features ----------------
def shape(w):
    s = re.sub(r"[A-Z]", "X", w)
    s = re.sub(r"[a-z]", "x", s)
    s = re.sub(r"[0-9]", "d", s)
    return re.sub(r"(.)\1+", r"\1\1", s)


def word_features(words, i):
    w = words[i]
    f = {"bias": 1.0, "w.lower": w.lower(), "w.shape": shape(w), "w.isupper": w.isupper(), "w.istitle": w.istitle(),
         "w.isdigit": w.isdigit(), "w.len": min(len(w), 12), "p2": w[:2].lower(), "p3": w[:3].lower(),
         "s2": w[-2:].lower(), "s3": w[-3:].lower(), "s4": w[-4:].lower(), "hyphen": "-" in w}
    for d in (-2, -1, 1, 2):
        j = i + d
        if 0 <= j < len(words):
            v = words[j]
            f[f"{d}.lower"] = v.lower()
            f[f"{d}.shape"] = shape(v)
            f[f"{d}.s3"] = v[-3:].lower()
        else:
            f[f"{d}.pad"] = True
    return f


def sent_features(words):
    return [word_features(words, i) for i in range(len(words))]


# ---------------- span metrics ----------------
def bio_spans(tags):
    spans, start, typ = [], None, None
    for i, t in enumerate(list(tags) + ["O"]):
        if t.startswith("B-") or t == "O" or (t.startswith("I-") and t[2:] != typ):
            if start is not None:
                spans.append((start, i, typ))
                start, typ = None, None
            if t.startswith("B-") or t.startswith("I-"):
                start, typ = i, t[2:]
    return spans


def span_prf(gold_sets, pred_sets, typ=None):
    tp = fp = fn = 0
    for g, p in zip(gold_sets, pred_sets):
        if typ:
            g = {s for s in g if s[-1] == typ}
            p = {s for s in p if s[-1] == typ}
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def grouped_bootstrap_f1(gold_by_group, pred_by_group, typ=None, reps=1000, seed=1729):
    """Bootstrap CI for micro span F1, resampling documents (groups)."""
    rng = np.random.default_rng(seed)
    n = len(gold_by_group)
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        vals.append(span_prf([gold_by_group[i] for i in idx], [pred_by_group[i] for i in idx], typ)["f1"])
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]
