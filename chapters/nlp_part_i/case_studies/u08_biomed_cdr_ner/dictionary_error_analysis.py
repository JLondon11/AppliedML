"""Error analysis for the BC5CDR dictionary baseline: which strings produce its chemical false
positives, and how long chemical and disease mentions are (in words)."""
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from biomed_common import bio_spans, doc_to_bio, load_cdr  # noqa: E402

HERE = Path(__file__).resolve().parent
dev, train = load_cdr("devel"), load_cdr("train")
lengths = {"Chemical": [], "Disease": []}
for d in dev:
    for e in d["spans"]:
        lengths[e["type"]].append(len(e["text"].split()))
lex = {}
for d in train:
    for s in doc_to_bio(d):
        w = [t[0].lower() for t in s["tokens"]]
        for a, b, t in bio_spans(s["tags"]):
            lex[tuple(w[a:b])] = t
maxlen = max(map(len, lex))
fp = collections.Counter()
for d in dev:
    gold = {(e["start"], e["end"], e["type"]) for e in d["spans"]}
    for s in doc_to_bio(d):
        w, i = [t[0].lower() for t in s["tokens"]], 0
        while i < len(w):
            for L in range(min(maxlen, len(w) - i), 0, -1):
                k = tuple(w[i:i + L])
                if k in lex:
                    span = (s["tokens"][i][1], s["tokens"][i + L - 1][2], lex[k])
                    if span not in gold and lex[k] == "Chemical":
                        fp[" ".join(k)] += 1
                    i += L - 1
                    break
            i += 1
tot = sum(fp.values())
out = {"mean_words": {k: float(np.mean(v)) for k, v in lengths.items()},
       "dictionary_chemical_fp": tot, "top_chemical_fp": dict(fp.most_common(10)),
       "share_fp_le4_chars": float(sum(v for k, v in fp.items() if len(k) <= 4) / tot)}
(HERE / "results/dictionary_error_analysis.json").write_text(json.dumps(out, indent=2))
print(out)
