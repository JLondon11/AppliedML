"""Secondary analysis for the IMDb application: how much text BERT-mini's 256-token limit
removes, how negation correlates with length, and how predictions spread over confidence bins.
Reconstructs the matched 2,000-review test sample with the same seeded procedure as run.py."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, SEED  # noqa: E402
from run import BERT, BERT_REV, clean  # noqa: E402

HERE = Path(__file__).resolve().parent
P = pd.read_csv(HERE / "results/matched_test_probabilities.csv")
train, test = pd.read_parquet(DATA / "imdb/train.parquet"), pd.read_parquet(DATA / "imdb/test.parquet")
rng = np.random.default_rng(SEED)
rng.permutation(len(train))  # advance the generator exactly as run.py does
tidx = rng.permutation(len(test))
tpos, tneg = tidx[test.label.values[tidx] == 1], tidx[test.label.values[tidx] == 0]
T = test.iloc[np.concatenate([tpos[:1000], tneg[:1000]])].reset_index(drop=True)
T["text"] = T.text.map(clean)
assert (T.label.values == P.label.values).all() and (T.text.str.split().str.len().values == P.n_words.values).all()
tok = AutoTokenizer.from_pretrained(BERT, revision=BERT_REV)
ntok = np.array([len(tok(t)["input_ids"]) for t in T.text])
ratio = float((P.n_words / ntok).median())
bins = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
out = {"median_words_per_subword_token": ratio, "approx_words_kept_at_256": 256 * ratio,
       "share_truncated_all": float((ntok > 256).mean()),
       "share_truncated_by_tertile": {b: float((ntok[P.length_bin == b] > 256).mean()) for b in ("short", "medium", "long")},
       "mean_words_negation": float(P.n_words[P.negation].mean()), "mean_words_no_negation": float(P.n_words[~P.negation].mean()),
       "share_with_negation": float(P.negation.mean()),
       "confidence_bin_counts": {n: np.histogram(np.maximum(P[n], 1 - P[n]), bins=bins)[0].tolist() for n in ("TF-IDF + LR", "Word2Vec mean + LR", "BERT-mini fine-tuned")}}
(HERE / "results/truncation_analysis.json").write_text(json.dumps(out, indent=2))
print(out)
