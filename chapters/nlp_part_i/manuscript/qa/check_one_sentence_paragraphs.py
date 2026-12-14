"""QA check: list body-text paragraphs of the chapter that contain exactly one sentence.

A paragraph is a run of non-blank source lines outside floats, lists and listings (comment lines do
not end a paragraph, as in LaTeX). Display equations and quotes count as part of the paragraph that
contains them. Exits with status 1 if any one-sentence paragraph is found."""
import re, sys
from pathlib import Path
P = Path(__file__).resolve().parents[1] / "Chapter8_NLP_Part_I.tex"
FLOATS = ("figure", "table", "lstlisting", "itemize", "enumerate", "description", "tabular", "tabularx",
          "thebibliography", "tcolorbox", "verbatim", "minipage", "center", "longtable", "algorithm", "algorithmic")
lines = open(P, encoding="utf-8").read().split("\n")
start = next(i for i, l in enumerate(lines) if l.startswith("\\begin{document}"))
ABBR = r"(?:e\.g|i\.e|et al|Fig|Eq|Eqs|Sec|vs|cf|approx|etc|Dr|No|Ref|Vol|pp|U\.S|St)\."

def sentences(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\begin\{(equation|align|gather|multline)\*?\}.*?\\end\{\1\*?\}", " EQ ", t, flags=re.S)
    t = re.sub(r"\$[^$]*\$|\\\(.*?\\\)|\\\[.*?\\\]", " M ", t, flags=re.S)
    t = re.sub(r"\\(cite|ref|label|eqref|path|url|Res)\{[^}]*\}(\{[^}]*\})?", " X ", t)
    t = re.sub(ABBR, "ABBR", t)
    t = re.sub(r"\b([A-Z])\.", r"\1", t)           # initials
    t = re.sub(r"(\d)\.(\d)", r"\1\2", t)           # decimals
    parts = [p for p in re.split(r"(?<=[.?!])[\"'}\)]*\s+", t.strip()) if re.search(r"[A-Za-z]{3,}", p)]
    return parts

depth = []
block, blocks = [], []
for i in range(start + 1, len(lines)):
    l = lines[i]
    for m in re.finditer(r"\\(begin|end)\{(\w+)\*?\}", l):
        if m.group(2) in FLOATS:
            if m.group(1) == "begin": depth.append(m.group(2))
            elif depth: depth.pop()
    inside = bool(depth) or re.match(r"\s*\\(begin|end)\{(" + "|".join(FLOATS) + r")", l)
    if l.lstrip().startswith("%") and not inside:
        continue
    if l.strip() == "" or inside:
        if block: blocks.append(block); block = []
        continue
    if re.match(r"\s*\\(chapter|section|subsection|subsubsection|problemnumber|input|include|newpage|clearpage|bibliographystyle|bibliography|printbibliography|end\{document|maketitle|tableofcontents|vspace|noindent\s*$|centering|item)\b", l):
        if block: blocks.append(block); block = []
        continue
    block.append(i)
if block: blocks.append(block)

out = []
for b in blocks:
    text = " ".join(lines[j] for j in b)
    body = re.sub(r"^\s*\\paragraph\{[^}]*\}", "", text)
    prose = re.sub(r"\\begin\{(equation|align)\*?\}.*?\\end\{\1\*?\}", " ", body, flags=re.S)
    prose = re.sub(r"\\(FloatBarrier|problemnumber|end\{\w+\}|begin\{\w+\})", " ", prose)
    if len(re.findall(r"[A-Za-z]{3,}", re.sub(r"\\[A-Za-z]+", " ", prose))) < 6:
        continue
    s = sentences(body)
    if len(s) == 1:
        out.append((b[0] + 1, b[-1] + 1, text))
for a, z, t in out:
    print(f"{a}-{z}: {t[:220]}")
print(len(out), "one-sentence paragraphs", file=sys.stderr)
sys.exit(1 if out else 0)
