"""Figure: published GPT-4 results on academic benchmarks (OpenAI, 2023, Table 2).

Values are transcribed from Table 2 of the GPT-4 Technical Report (arXiv:2303.08774) and are not
re-measured here. Columns: GPT-4, GPT-3.5, best external language model evaluated few-shot
(LM SOTA) and best result including benchmark-specific tuning (SOTA). DROP is an F1 score; the
others are accuracies or pass rates in percent. The report notes that part of the GSM-8K training
set was included in GPT-4's pre-training mix. TruthfulQA results appear only as a bar chart
(Figure 7 of the report) and are therefore not included. Writes results/gpt4_benchmarks.json.
"""
import sys
import numpy as np
from tf_common import HERE, write
sys.path.insert(0, str(HERE.parent / "case_studies"))
from common import GREEN, NAVY, SLATE, VIOLET, figure_style, panel, save_figure  # noqa: E402

SOURCE = "OpenAI (2023), GPT-4 Technical Report, arXiv:2303.08774, Table 2"
ROWS = [  # benchmark, GPT-4, GPT-3.5, LM SOTA, SOTA, GPT-4 setting
    ("MMLU", 86.4, 70.0, 70.7, 75.2, "5-shot"),
    ("HellaSwag", 95.3, 85.5, 84.2, 85.6, "10-shot"),
    ("ARC (Challenge)", 96.3, 85.2, 85.2, 86.5, "25-shot"),
    ("WinoGrande", 87.5, 81.6, 85.1, 85.1, "5-shot"),
    ("HumanEval", 67.0, 48.1, 26.2, 65.8, "0-shot"),
    ("DROP (F1)", 80.9, 64.1, 70.8, 88.4, "3-shot"),
    ("GSM-8K$^{*}$", 92.0, 57.1, 58.8, 87.3, "5-shot CoT"),
]
SERIES = [("GPT-4", NAVY), ("GPT-3.5", SLATE), ("best external LM, few-shot", VIOLET), ("best result incl. task-specific tuning", GREEN)]
plt = figure_style()
fig, ax = plt.subplots(figsize=(7.4, 3.5))
y = np.arange(len(ROWS))[::-1]
h = 0.19
for k, (name, col) in enumerate(SERIES):
    ax.barh(y + (1.5 - k) * h, [r[1 + k] for r in ROWS], height=h, color=col, label=name)
for yi, r in zip(y, ROWS):
    ax.text(r[1] + 0.8, yi + 1.5 * h, f"{r[1]:.1f}", va="center", fontsize=6.5, color=NAVY)
ax.set_yticks(y); ax.set_yticklabels([f"{r[0]} ({r[5]})" for r in ROWS], fontsize=7.5)
ax.set_xlim(0, 105); ax.set_xlabel("Score (accuracy or pass rate in %, F1 for DROP)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False, fontsize=6.8)
save_figure(fig, HERE / "figures", "tf_gpt4_published_benchmarks")
write("gpt4_benchmarks", {"source": SOURCE, "columns": ["GPT-4", "GPT-3.5", "LM SOTA", "SOTA", "GPT-4 setting"],
                          "rows": [list(r) for r in ROWS],
                          "note": "Part of the GSM-8K training set was included in GPT-4's pre-training mix (report, Table 2 note)."})
