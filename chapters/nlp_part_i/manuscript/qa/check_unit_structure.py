"""QA check: every Application and Case Study states Problem, Objective, Models, Metrics, Results
and Conclusion, as run-in \\paragraph headings in that order. A section's scope runs to the next
heading of the same or higher level, or to a nested Application/Case Study, whichever comes first.
Exits with status 1 if any section fails."""
import re
import sys
from pathlib import Path

s = (Path(__file__).resolve().parents[1] / "Chapter8_NLP_Part_I.tex").read_text(encoding="utf-8")
s = s[s.index("\\begin{document}"):]
NEED = ["Problem", "Objective", "Models", "Metrics", "Results", "Conclusion"]
LEVEL = {"section": 1, "subsection": 2, "subsubsection": 3}
heads = [(m.start(), LEVEL[m.group(1)], m.group(2)) for m in re.finditer(r"\\(section|subsection|subsubsection)\{([^}]*)\}", s)]
bad = 0
for i, (pos, lev, title) in enumerate(heads):
    if not re.match(r"(Application|Case Study):", title):
        continue
    end = len(s)
    for p2, l2, t2 in heads[i + 1:]:
        if l2 <= lev or re.match(r"(Application|Case Study):", t2):
            end = p2
            break
    found = [x for x in re.findall(r"\\paragraph\{(\w+)\.\}", s[pos:end]) if x in NEED]
    ok = found == NEED
    bad += not ok
    print(("OK   " if ok else "FAIL ") + title + ("" if ok else f"  found={found}"))
sys.exit(1 if bad else 0)
