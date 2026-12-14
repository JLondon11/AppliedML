"""Secondary analysis of the Tatoeba translation outputs (reads results/test_translations.csv).

Rebuilds the same seeded split as run.py to obtain the training targets, then reports for each system:
  exact-match rate against the single reference (case- and spacing-insensitive),
  share of outputs that reproduce a French sentence from the training split verbatim,
  hypothesis/reference length ratio (tokens),
  exact-match rate by source-length bucket,
and stores a few test sentences per length bucket for the chapter's examples.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, SEED  # noqa: E402

HERE = Path(__file__).resolve().parent
TOK = re.compile(r"[\w']+|[^\w\s]")
norm = lambda s: " ".join(TOK.findall(str(s).lower()))

rows = [l.split("\t")[:2] for l in (DATA / "tatoeba_fra_eng/data/fra.txt").read_text(encoding="utf-8").split("\n") if "\t" in l]
first = {}
for en, fr in rows:
    first.setdefault(en, fr)
pairs = sorted(first.items())
sel = np.random.default_rng(SEED).choice(len(pairs), 10000, replace=False)
train = [pairs[i] for i in sel][:8000]
train_targets = {norm(f) for _, f in train}

d = pd.read_csv(HERE / "results/test_translations.csv")
systems = ["Word lookup", "LSTM seq2seq", "LSTM + attention"]
ref = d.reference.map(norm)
bucket = pd.cut(d.source_tokens, [0, 4, 6, 8, 99], labels=["1-4", "5-6", "7-8", "9+"])
out = {"n_test": len(d), "reference_in_training_targets": float(ref.isin(train_targets).mean()), "systems": {}}
for s in systems:
    h = d[s].map(norm)
    em = h == ref
    out["systems"][s] = {
        "exact_match": float(em.mean()),
        "output_in_training_targets": float(h.isin(train_targets).mean()),
        "length_ratio": float(h.str.split().str.len().sum() / ref.str.split().str.len().sum()),
        "exact_match_by_length": {str(b): float(em[bucket == b].mean()) for b in bucket.cat.categories},
    }
examples = {}
rng = np.random.default_rng(SEED)
for b in bucket.cat.categories:
    idx = rng.choice(np.where(bucket == b)[0], 4, replace=False)
    examples[str(b)] = [{"i": int(i), "source": d.source[i], "reference": d.reference[i], **{s: d[s][i] for s in systems}} for i in idx]
out["examples"] = examples
(HERE / "results/output_analysis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=1))
