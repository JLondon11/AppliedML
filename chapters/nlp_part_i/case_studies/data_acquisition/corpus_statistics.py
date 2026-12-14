"""Corpus statistics for the biomedical datasets used in Chapter 8 (NCBI Disease, BC5CDR),
computed from the pinned files. Writes corpus_statistics.json next to this script."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from biomed_common import bio_spans, load_cdr, load_ncbi  # noqa: E402

out = {"ncbi": {}, "cdr": {}}
for split in ("train", "devel", "test"):
    s = load_ncbi(split)
    out["ncbi"][split] = {"sentences": len(s), "tokens": sum(map(len, s)),
                          "mentions": sum(len(bio_spans([t for _, t in x])) for x in s)}
for split in ("train", "devel"):
    d = load_cdr(split)
    out["cdr"][split] = {"abstracts": len(d), "chemical": sum(e["type"] == "Chemical" for x in d for e in x["spans"]),
                         "disease": sum(e["type"] == "Disease" for x in d for e in x["spans"]),
                         "cid_relations": sum(len(x["relations"]) for x in d)}
(Path(__file__).parent / "corpus_statistics.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out))
