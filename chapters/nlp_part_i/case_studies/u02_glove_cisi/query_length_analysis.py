"""Secondary analysis for the CISI GloVe case study: are the queries on which GloVe beats
Word2Vec longer than those on which it loses? Mann-Whitney U test on content-word counts."""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval_common import load_cisi, tokenize  # noqa: E402

HERE = Path(__file__).resolve().parent
_, queries, _ = load_cisi()
p = pd.read_csv(HERE / "results/per_query_metrics.csv", dtype={"query_id": str})
g = p[p.method == "GloVe"].set_index("query_id").AP
w = p[p.method == "Word2Vec (SGNS)"].set_index("query_id").AP.loc[g.index]
L = pd.Series({k: len(tokenize(queries[k])) for k in g.index})
u = mannwhitneyu(L[g > w], L[w > g])
out = {"median_len_glove_wins": float(L[g > w].median()), "median_len_word2vec_wins": float(L[w > g].median()),
       "mannwhitney_u": float(u.statistic), "p_value": float(u.pvalue), "median_len_all": float(L.median())}
(HERE / "results/query_length_analysis.json").write_text(json.dumps(out, indent=2))
print(out)
