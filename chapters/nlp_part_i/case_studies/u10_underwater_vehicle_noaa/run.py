"""Application: Underwater Vehicle Marine Knowledge Systems (NOAA Okeanos Explorer, ROV Deep Discoverer).

Real mission-log experiment. Scientists annotate ROV dives in real time (SeaScribe event
logs); each annotation carries a free-text comment, the vehicle CTD depth/temperature/oxygen
at that instant, and annotator-assigned taxonomy (e.g., phylum). Task: map the free-text
observation to the structured phylum field, which is how a marine knowledge repository
grounds narrative mission notes into a queryable catalog.

Data: NOAA Ocean Exploration cruises EX2306 "Seascape Alaska 5" (Aleutians, 2023; 19 dives)
and EX2205 "Voyage to the Ridge 2" (Mid-Atlantic Ridge, 2022; 10 dives). Two protocols:
(1) in-domain leave-dives-out: 5-fold GroupKFold over EX2306 dives; (2) external cruise test:
train on all EX2306, test on EX2205 (different ocean basin, different annotation team). Labels: phylum, with phyla < 20 training examples merged
into "Other". Only annotations with both a non-empty comment and a phylum are used.
Systems: majority class; common-name lexicon rules; TF-IDF word+char n-gram logistic
regression; frozen sentence-transformers/all-MiniLM-L6-v2 embeddings + logistic regression.
Metrics: accuracy and macro-F1 with bootstrap CIs over test annotations; per-class F1.
Grounding: external-test predictions for EX2205 DIVE01 aligned to its 1 Hz ROV depth track.
NOTE: Deep Discoverer is a remotely operated vehicle (ROV), not an AUV.
"""
from __future__ import annotations

import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, SEED, bootstrap_ci, environment, seed_everything, write_json  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = DATA / "noaa_okeanos"
LEXICON = [  # common-name rules applied in order (standard deep-sea field vocabulary)
    ("Porifera", r"sponge|hexactinellid|demosponge|glass sponge"),
    ("Echinodermata", r"star|urchin|crinoid|cucumber|brittle|ophiuroid|holothur|asteroid|echino|feather star|basket"),
    ("Cnidaria", r"coral|anemone|sea pen|pennatul|gorgon|octocoral|primno|bamboo|black coral|antipath|hydroid|jelly|siphonophore|zoanthid|soft coral|isidid|whip"),
    ("Arthropoda", r"crab|shrimp|lobster|amphipod|isopod|pycnogonid|sea spider|prawn|king crab|krill"),
    ("Mollusca", r"octopus|squid|snail|clam|gastropod|bivalve|nudibranch|mussel|whelk|scallop|limpet|chiton"),
    ("Chordata", r"fish|rockfish|grenadier|eel|skate|shark|sablefish|flatfish|sole|poacher|snailfish|cod|ray|tunicate|ascidian|salp|lumpsucker|sculpin|zoarc|halibut"),
]


def load():
    frames = []
    for f in sorted(glob.glob(str(ROOT / "ex2[23]0[56]/EX*_ANNOTATIONS.csv"))):
        d = pd.read_csv(f, skiprows=2, low_memory=False)
        d["cruise"] = Path(f).parent.name.upper()
        frames.append(d)
    d = pd.concat(frames, ignore_index=True).copy()
    d = d[d.Comment.notna() & d.Phylum.notna()].copy()
    d["text"] = d.Comment.astype(str).str.replace(r"^EX\d+_DIVE\d+\s*", "", regex=True).str.strip()
    d = d[d.text.str.len() > 1]
    d["time"] = pd.to_datetime(d["Start Date"], format="%Y%m%dT%H%M%S.%fZ", utc=True)
    d["depth_m"] = pd.to_numeric(d["SBECTD9PLUSDEEPDISCOVERER_23978_Depth (m)"], errors="coerce")
    return d


def lexicon_predict(texts, default):
    out = []
    for t in texts:
        t = t.lower()
        lab = default
        for name, pat in LEXICON:
            if re.search(pat, t):
                lab = name
                break
        out.append(lab)
    return np.array(out)


def main():
    seed_everything()
    d = load()
    tr, te = d[d.cruise == "EX2306"].copy(), d[d.cruise == "EX2205"].copy()
    keep = tr.Phylum.value_counts()
    keep = set(keep[keep >= 20].index)
    for df in (tr, te):
        df["label"] = df.Phylum.where(df.Phylum.isin(keep), "Other")
    classes = sorted(set(tr.label))
    ytr, yte = tr.label.values, te.label.values
    preds = {}
    majority = tr.label.value_counts().idxmax()
    preds["Majority class"] = np.array([majority] * len(te))
    preds["Lexicon rules"] = lexicon_predict(te.text, "Other")
    tfidf = make_pipeline(FeatureUnion([
        ("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2))]),
        LogisticRegression(max_iter=3000, C=5.0, class_weight="balanced"))
    tfidf.fit(tr.text, ytr)
    preds["TF-IDF + LR"] = tfidf.predict(te.text)
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41", device="cpu")
    Etr = enc.encode(tr.text.tolist(), batch_size=64, normalize_embeddings=True)
    Ete = enc.encode(te.text.tolist(), batch_size=64, normalize_embeddings=True)
    mini = LogisticRegression(max_iter=3000, C=10.0, class_weight="balanced").fit(Etr, ytr)
    preds["MiniLM + LR"] = mini.predict(Ete)

    from sklearn.base import clone
    from sklearn.model_selection import GroupKFold
    cv = {"TF-IDF + LR": [], "MiniLM + LR": [], "Lexicon rules": []}
    groups = tr["Dive Name"].values
    for f_tr, f_te in GroupKFold(n_splits=5).split(tr.text, ytr, groups):
        m1 = clone(tfidf).fit(tr.text.iloc[f_tr], ytr[f_tr])
        cv["TF-IDF + LR"].append(f1_score(ytr[f_te], m1.predict(tr.text.iloc[f_te]), average="macro", labels=classes, zero_division=0))
        m2 = LogisticRegression(max_iter=3000, C=10.0, class_weight="balanced").fit(Etr[f_tr], ytr[f_tr])
        cv["MiniLM + LR"].append(f1_score(ytr[f_te], m2.predict(Etr[f_te]), average="macro", labels=classes, zero_division=0))
        cv["Lexicon rules"].append(f1_score(ytr[f_te], lexicon_predict(tr.text.iloc[f_te], "Other"), average="macro", labels=classes, zero_division=0))
    cv = {k: {"fold_macro_f1": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for k, v in cv.items()}
    print("leave-dives-out", {k: round(v["mean"], 3) for k, v in cv.items()})

    metrics = {}
    for name, p in preds.items():
        acc = accuracy_score(yte, p)
        mf1 = f1_score(yte, p, average="macro", labels=classes, zero_division=0)
        n = len(yte)
        metrics[name] = {
            "accuracy": acc, "accuracy_ci95": bootstrap_ci(lambda i: accuracy_score(yte[i], p[i]), n=n),
            "macro_f1": mf1, "macro_f1_ci95": bootstrap_ci(lambda i: f1_score(yte[i], p[i], average="macro", labels=classes, zero_division=0), n=n),
            "per_class": {c: v for c, v in classification_report(yte, p, labels=classes, output_dict=True, zero_division=0).items() if c in classes},
        }
        print(name, round(acc, 3), round(mf1, 3))

    te_out = te[["cruise", "Dive Name", "time", "depth_m", "text", "Phylum", "label"]].copy()
    for name, p in preds.items():
        te_out[name] = p
    (HERE / "results").mkdir(exist_ok=True)
    te_out.to_csv(HERE / "results/test_annotations_predictions.csv", index=False)
    track = pd.read_csv(ROOT / "ex2205_dive01/EX2205_DIVE01_20220720/EX2205_DIVE01_RovTrack1Hz.csv")
    track = track[track.DEPTH.notna()][["UNIXTIME", "DEPTH"]]
    track.iloc[::10].to_csv(HERE / "results/ex2205_dive01_depth_0p1hz.csv", index=False)
    write_json(HERE / "results/metrics.json", {
        "dataset": "NOAA Ocean Exploration Okeanos Explorer SeaScribe dive annotations, EX2306 (train) and EX2205 (external test)",
        "vehicle": "ROV Deep Discoverer (remotely operated vehicle)",
        "sizes": {"train_annotations": len(tr), "test_annotations": len(te), "train_dives": int(tr["Dive Name"].nunique()),
                  "test_dives": int(te["Dive Name"].nunique()), "classes": classes,
                  "train_class_counts": tr.label.value_counts().to_dict(), "test_class_counts": te.label.value_counts().to_dict()},
        "encoder": {"model": "sentence-transformers/all-MiniLM-L6-v2", "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "frozen": True},
        "external_test_metrics": metrics, "leave_dives_out_cv_EX2306": cv, "environment": environment(),
    })


if __name__ == "__main__":
    main()
