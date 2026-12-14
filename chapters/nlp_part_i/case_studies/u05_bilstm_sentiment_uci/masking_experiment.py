"""Controlled experiment behind the masking figure: how padding and masking affect the BiLSTM.

Same in-domain split, vocabulary, hyperparameters and seeds as run.py; only the pooling changes:
  packed_masked    sequences packed (neither LSTM direction reads padding), mean over valid positions
  padded_masked    every sentence padded to 40 tokens and the LSTM run over the padding,
                   mean over valid positions only
  padded_unmasked  as above, mean over all 40 positions
Also records the share of padding in the padded training batches and one real training batch
(the first batch of the first epoch for seed 1729) for panel (a) of the figure.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import SEED, environment, seed_everything, write_json  # noqa: E402
from run import POOLING, TOK, load, train_bilstm  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    seed_everything()
    torch.set_num_threads(2)
    df = load()
    strat = df.source + df.label.astype(str)
    tr, rest = train_test_split(df, test_size=0.30, stratify=strat, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=strat.loc[rest.index], random_state=SEED)
    seeds = [SEED, SEED + 1, SEED + 2]
    acc = {p: [] for p in POOLING}
    for p in POOLING:
        for s in seeds:
            pred = train_bilstm(tr, va, s, pooling=p)[0]
            acc[p].append(float(accuracy_score(te.label, pred(te.text) >= 0.5)))
            print(p, s, acc[p][-1], flush=True)
    lengths = np.array([min(len(TOK.findall(t.lower())), 40) for t in tr.text])
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(tr), generator=g)          # same first permutation as train_bilstm(seed=SEED)
    batches = perm.split(32)
    pad_share = [float(1 - lengths[b.numpy()].sum() / (40 * len(b))) for b in batches]
    first = tr.iloc[batches[0].numpy()]
    write_json(HERE / "results/masking_experiment.json", {
        "protocol": "in-domain split of run.py; BiLSTM hyperparameters of run.py; pooling varied",
        "seeds": seeds, "test_n": len(te), "accuracy": acc,
        "accuracy_mean": {p: float(np.mean(v)) for p, v in acc.items()},
        "accuracy_sd": {p: float(np.std(v, ddof=1)) for p, v in acc.items()},
        "padding_share_per_batch": pad_share,
        "padding_share_overall": float(1 - lengths.sum() / (40 * len(lengths))),
        "first_batch": [{"text": t, "source": s, "label": int(y), "tokens": TOK.findall(t.lower())[:40]}
                        for t, s, y in zip(first.text, first.source, first.label)],
        "environment": environment(),
    })


if __name__ == "__main__":
    main()
