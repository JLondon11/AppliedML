"""Secondary analysis for the BiLSTM sentiment application: sentence lengths and vocabulary
overlap between the three UCI sources (share of a held-out source's tokens seen in the other two)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import TOK, load  # noqa: E402

HERE = Path(__file__).resolve().parent
df = load()
df["toks"] = df.text.str.lower().map(TOK.findall)
out = {"median_tokens": float(df.toks.str.len().median()), "iqr_tokens": [float(x) for x in np.percentile(df.toks.str.len(), [25, 75])],
       "token_coverage_by_other_sources": {}}
for held in ("IMDb", "Yelp", "Amazon"):
    seen = {t for ts in df[df.source != held].toks for t in ts}
    toks = [t for ts in df[df.source == held].toks for t in ts]
    out["token_coverage_by_other_sources"][held] = float(np.mean([t in seen for t in toks]))
(HERE / "results/vocabulary_overlap.json").write_text(json.dumps(out, indent=2))
print(out)
