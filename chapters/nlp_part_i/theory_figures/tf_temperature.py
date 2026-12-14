"""Figure: softmax temperature applied to a real language model's next-token distribution.

Model: DistilGPT-2 (distilbert/distilgpt2, pinned revision). For two prompts, the next-token
logits z are rescaled as softmax(z / T). (a) entropy of the next-token distribution, in bits, as a
function of T; (b) probabilities of the five most likely next tokens for the factual prompt at
T = 0.5, 1 and 1.5. Writes results/temperature.json.
"""
import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tf_common import DISTILGPT2, HERE, write
sys.path.insert(0, str(HERE.parent / "case_studies"))
from common import GREEN, NAVY, ORANGE, SLATE, VIOLET, figure_style, panel, save_figure  # noqa: E402

name, rev = DISTILGPT2
tok = AutoTokenizer.from_pretrained(name, revision=rev)
lm = AutoModelForCausalLM.from_pretrained(name, revision=rev).eval()
PROMPTS = {"factual": "The Eiffel Tower is located in the city of", "open-ended": "My favourite thing to do on a Sunday is"}
Ts = np.round(np.arange(0.1, 2.51, 0.05), 2)
out = {}
for k, p in PROMPTS.items():
    with torch.no_grad():
        z = lm(**tok(p, return_tensors="pt")).logits[0, -1].double().numpy()
    ent = []
    for T in Ts:
        q = np.exp((z - z.max()) / T); q /= q.sum()
        ent.append(float(-(q[q > 0] * np.log2(q[q > 0])).sum()))
    top = np.argsort(-z)[:5]
    probs = {}
    for T in (0.5, 1.0, 1.5):
        q = np.exp((z - z.max()) / T); q /= q.sum()
        probs[str(T)] = [float(q[i]) for i in top]
    out[k] = {"prompt": p, "entropy_bits": dict(zip(map(float, Ts), ent)), "top_tokens": [tok.decode([int(i)]) for i in top],
              "top_probs": probs}
    print(k, out[k]["top_tokens"], {t: [round(x, 3) for x in v] for t, v in probs.items()}, ent[Ts.tolist().index(1.0)])

plt = figure_style()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"wspace": 0.32})
ax = axs[0]
for k, col in (("factual", NAVY), ("open-ended", ORANGE)):
    ax.plot(Ts, list(out[k]["entropy_bits"].values()), color=col, lw=1.5, label=f"{k}: {PROMPTS[k]} ...")
ax.axvline(1.0, color=SLATE, lw=0.8, ls=":")
ax.set_xlabel("Temperature $T$"); ax.set_ylabel("Next-token entropy (bits)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.5, frameon=False)
panel(ax, "a")
ax = axs[1]
r = out["factual"]; x = np.arange(5)
for j, (T, col) in enumerate((("0.5", VIOLET), ("1.0", NAVY), ("1.5", GREEN))):
    ax.bar(x + (j - 1) * 0.26, r["top_probs"][T], width=0.26, color=col, label=f"$T$ = {T}")
ax.set_xticks(x); ax.set_xticklabels([repr(t.strip()) if t.strip() else repr(t) for t in r["top_tokens"]], fontsize=7)
ax.set_ylabel("Probability"); ax.set_xlabel("Five most likely next tokens, factual prompt")
ax.legend(fontsize=6.5, frameon=False)
panel(ax, "b")
save_figure(fig, HERE / "figures", "tf_temperature_distilgpt2")
write("temperature", {"model": f"{name}@{rev}", "results": out})
