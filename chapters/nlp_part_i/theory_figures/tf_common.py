"""Shared loaders for the theory-section figures of Chapter 8 (NLP Part I).

Every figure in this folder is computed from a real corpus or a real trained model:
  GloVe 6B 100-d vectors (Wikipedia 2014 + Gigaword 5), via gensim-data 'glove-wiki-gigaword-100'
  skip-gram Word2Vec trained here on the 25,000 IMDb training reviews (stanfordnlp/imdb, pinned)
  DistilGPT-2 (distilbert/distilgpt2, pinned revision) for next-token distributions
Each script writes its figure to figures/ and the numbers it plots to results/<name>.json.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "case_studies"))
from common import DATA, SEED, environment  # noqa: E402,F401

MODELS = DATA / "models"
GLOVE_NAME = "glove-wiki-gigaword-100"
DISTILGPT2 = ("distilbert/distilgpt2", "2290a62682d06624634c1f46a6ad5be0f47f38aa")
TOK = re.compile(r"[a-z0-9']+")


def glove():
    import gensim.downloader as api
    return api.load(GLOVE_NAME)


def imdb_word2vec():
    """Skip-gram with negative sampling on the IMDb training reviews; cached after the first run."""
    from gensim.models import Word2Vec
    path = MODELS / "imdb_sg_w2v_100.model"
    if path.exists():
        return Word2Vec.load(str(path))
    import pandas as pd
    df = pd.read_parquet(DATA / "imdb/train.parquet")
    sents = [TOK.findall(t.lower().replace("<br />", " ")) for t in df.text]
    m = Word2Vec(sents, vector_size=100, window=5, min_count=5, sg=1, negative=10, epochs=5, workers=2, seed=SEED)
    MODELS.mkdir(parents=True, exist_ok=True)
    m.save(str(path))
    return m


def write(name, obj):
    obj = {**obj, "environment": environment()}
    (HERE / "results" / f"{name}.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False))
