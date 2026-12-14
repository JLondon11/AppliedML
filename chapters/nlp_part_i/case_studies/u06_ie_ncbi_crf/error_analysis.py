"""Error analysis for the NCBI CRF extraction: share of false positives that overlap a gold
mention (boundary errors), and the most frequent false-positive and false-negative strings."""
import json
from pathlib import Path

import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from biomed_common import bio_spans, load_ncbi  # noqa: E402

HERE = Path(__file__).resolve().parent
s = pd.read_csv(HERE / "results/test_span_predictions.csv")
fp, fn, gold = s[s.predicted & ~s.gold], s[s.gold & ~s.predicted], s[s.gold]
boundary = sum(((gold[gold.sentence == r.sentence].start < r.end) & (gold[gold.sentence == r.sentence].end > r.start)).any() for r in fp.itertuples())
out = {"false_positives": int(len(fp)), "false_negatives": int(len(fn)), "fp_overlapping_gold": int(boundary),
       "top_fp": fp.text.value_counts().head(8).to_dict(), "top_fn": fn.text.value_counts().head(8).to_dict(),
       "fn_all_caps_abbrev_share": float(fn.text.str.fullmatch(r"[A-Z0-9 \-]{2,8}").mean())}
# annotation convention: is "autosomal dominant/recessive" inside or just outside training mentions?
inc = exc = 0
for x in load_ncbi("train"):
    w = [a.lower() for a, _ in x]; t = [b for _, b in x]
    for i in range(len(w) - 1):
        if w[i] == "autosomal" and w[i + 1] in ("dominant", "recessive"):
            if t[i] != "O":
                inc += 1
            elif i + 2 < len(w) and t[i + 2].startswith("B"):
                exc += 1
out["train_autosomal_inside_mention"], out["train_autosomal_before_mention_outside"] = inc, exc
lex = {" ".join(w.lower() for w, _ in x[a:b]) for x in load_ncbi("train") for a, b, _ in bio_spans([t for _, t in x])}
g = gold.assign(seen=gold.text.str.lower().isin(lex))
out["crf_recall_unseen_strings"] = float(g[~g.seen].predicted.mean()); out["n_unseen_strings"] = int((~g.seen).sum())
out["crf_recall_seen_strings"] = float(g[g.seen].predicted.mean())
(HERE / "results/error_analysis.json").write_text(json.dumps(out, indent=2))
print(out)
