"""Figure: what each direction of a trained BiLSTM contributes, token by token.

The BiLSTM of the sentiment application (u05: packed sequences, masked mean pooling, seed 1729,
same in-domain split) is retrained here. Its logit is out(mean_t [h_t^fwd; h_t^bwd]) with a linear
output layer, so it decomposes exactly into a bias plus one term per position and direction:
w_fwd . h_t^fwd / T and w_bwd . h_t^bwd / T. The figure shows those terms for two held-out test
sentences used in the application's occlusion analysis (test rows 257 and 196).
Writes results/bilstm_directions.json.
"""
import sys
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from tf_common import HERE, SEED, write
sys.path.insert(0, str(HERE.parent / "case_studies"))
sys.path.insert(0, str(HERE.parent / "case_studies" / "u05_bilstm_sentiment_uci"))
from common import NAVY, ORANGE, figure_style, panel, save_figure, seed_everything  # noqa: E402
from run import TOK, encode, load, train_bilstm  # noqa: E402

seed_everything(); torch.set_num_threads(2)
df = load()
strat = df.source + df.label.astype(str)
tr, rest = train_test_split(df, test_size=0.30, stratify=strat, random_state=SEED)
va, te = train_test_split(rest, test_size=0.50, stratify=strat.loc[rest.index], random_state=SEED)
pred, model, stoi, _ = train_bilstm(tr, va, SEED)
model.eval()
W = model.out.weight.detach().numpy()[0]; bias = float(model.out.bias.detach())
H2 = model.lstm.hidden_size
out = {}
for row in (257, 196):
    text = te.text.iloc[row]
    toks = TOK.findall(text.lower())[:40]
    x = encode([text], stoi)
    with torch.no_grad():
        e = model.emb(x)
        T = len(toks)
        packed = nn.utils.rnn.pack_padded_sequence(e, torch.tensor([T]), batch_first=True, enforce_sorted=False)
        H, _ = model.lstm(packed)
        H, _ = nn.utils.rnn.pad_packed_sequence(H, batch_first=True)
        H = H[0, :T].numpy()
        logit = float(model(x)[0])
    fwd = H[:, :H2] @ W[:H2] / T; bwd = H[:, H2:] @ W[H2:] / T
    assert abs(bias + fwd.sum() + bwd.sum() - logit) < 1e-4
    out[row] = {"text": text, "tokens": toks, "forward": fwd.tolist(), "backward": bwd.tolist(), "bias": bias,
                "logit": logit, "p_positive": float(1 / (1 + np.exp(-logit))), "label": int(te.label.iloc[row])}
    print(row, toks, np.round(fwd, 2), np.round(bwd, 2), logit)

plt = figure_style()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"wspace": 0.3})
for ax, row, letter in zip(axs, (257, 196), "ab"):
    r = out[row]; n = len(r["tokens"]); xs = np.arange(n)
    ax.bar(xs - 0.2, r["forward"], width=0.4, color=NAVY, label="forward direction")
    ax.bar(xs + 0.2, r["backward"], width=0.4, color=ORANGE, label="backward direction")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(xs); ax.set_xticklabels(r["tokens"], rotation=40, ha="right", fontsize=7)
    ax.set_title(f"P(positive) = {r['p_positive']:.2f}, label {'positive' if r['label'] else 'negative'}", fontsize=8)
    if letter == "a":
        ax.set_ylabel("Contribution to logit")
        ax.legend(loc="lower left", fontsize=6.5, frameon=False)
    panel(ax, letter)
save_figure(fig, HERE / "figures", "tf_bilstm_direction_contributions")
write("bilstm_directions", {"model": "u05 BiLSTM, seed 1729, packed, masked mean", "sentences": out})
