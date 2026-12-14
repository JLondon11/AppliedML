"""Secondary analysis for the NOAA ROV application: do the two cruises' annotators write comments
in the same way? Compares comment length and how often a comment names an organism group that the
common-name lexicon recognizes, for the training (EX2306) and external test (EX2205) cruises."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import LEXICON, load  # noqa: E402

HERE = Path(__file__).resolve().parent
import re
d = load()
out = {}
for cruise, g in d.groupby("cruise"):
    words = g.text.str.split().str.len()
    names = g.text.str.lower().apply(lambda t: any(re.search(p, t) for _, p in LEXICON))
    out[cruise] = {"n": int(len(g)), "median_words": float(words.median()), "share_le2_words": float((words <= 2).mean()),
                   "share_naming_group": float(names.mean())}
import pandas as pd
p = pd.read_csv(HERE / "results/test_annotations_predictions.csv")
lex = dict(LEXICON)
out["EX2205_by_class_naming_share"] = {c: float(g.text.str.lower().str.contains(lex[c]).mean())
                                       for c, g in p.groupby("label") if c in lex}
naming = p.apply(lambda r: r["label"] in lex and bool(re.search(lex[r["label"]], r["text"].lower())), axis=1)
out["EX2205_tfidf_pred_share_cnidaria"] = float((p["TF-IDF + LR"] == "Cnidaria").mean())
out["EX2205_tfidf_pred_share_cnidaria_when_no_name"] = float((p.loc[~p.text.str.lower().apply(lambda t: any(re.search(q, t) for _, q in LEXICON)), "TF-IDF + LR"] == "Cnidaria").mean())
out["EX2205_true_share_cnidaria"] = float((p.label == "Cnidaria").mean())
(HERE / "results/annotation_style_analysis.json").write_text(json.dumps(out, indent=2))
print(out)
