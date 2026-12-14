"""Acquire and verify every real dataset used by the NLP Part I (Chapter 8) case studies.

Each dataset is fetched from a public GitHub mirror pinned to an exact commit, and
every file used by an experiment is verified against a recorded SHA-256 digest.
Datasets are NOT redistributed in this repository; this script is the retrieval
mechanism required by SCIENTIFIC_EXPERIMENT_CERTIFICATION_STANDARD.md (R9).

Usage:
    python acquire.py [--root ~/nlp1_data]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

SOURCES = {
    "djia_news": {
        "repo": "https://github.com/itlsqin/Combined_News_DJIA",
        "commit": "584285d6d5439dbd17dbd988a840930ae66b0ade",
        "original": "Kaggle 'Daily News for Stock Market Prediction' (Sun, 2016): Reddit WorldNews top-25 headlines + DJIA label, 2008-08-08..2016-07-01",
        "license": "CC BY-NC-SA 4.0 (Kaggle dataset page)",
        "files": {"dataset/Combined_News_DJIA.csv": "97679b1eb220a57802dcd6102aea00f2902f8114e6cc9b9bef95a9fbaaad1c61"},
    },
    "bc5cdr": {
        "repo": "https://github.com/openbiocorpora/biocreative-v-cdr",
        "commit": "60760fa529e6c8d73969ab14909b31a2d78825dd",
        "original": "BioCreative V Chemical-Disease Relation corpus (Li et al., 2016, Database baw068); 500 train + 500 development PubMed abstracts",
        "license": "BioCreative V CDR terms (research use); see original-data readme",
        "files": {
            "original-data/train/CDR_TrainingSet.PubTator.PubTator.txt": "a37e416daf5b3042ff98a1f3110e1efdb4454ee76ebc0dd7f5f4c2c77c4adb75",
            "original-data/devel/CDR_DevelopmentSet.PubTator.txt": "9e18d8e700168887a7919e62f67ac2ce2357e3f409a48ee992906abdd80fe3e5",
        },
    },
    "ncbi_disease": {
        "repo": "https://github.com/spyysalo/ncbi-disease",
        "commit": "5a266c6fc76fb2b5184cfa397ff0a5ecdb133aec",
        "original": "NCBI Disease Corpus (Dogan, Leaman & Lu, 2014, J Biomed Inform 47:1-10); 793 PubMed abstracts, official train/devel/test",
        "license": "Public domain (NCBI); see original-data/LICENSE",
        "files": {
            "conll/train.tsv": "5f87b0de649eccff21e6d6e49e304aace808056ecae55225ea31602192517be9",
            "conll/devel.tsv": "b4e1e7efcc2a35047bf2f3d281648357470e674f555d4a26a0049ac37d59cc61",
            "conll/test.tsv": "8f088ce45dc4746592188f9e69de3d89d87f3bb8f0ed8c4a287d018123fa148d",
        },
    },
    "tatoeba_fra_eng": {
        "repo": "https://github.com/dongmokevin/french-english_dataset",
        "commit": "89dac0076bf3620b972c0778ad647596154de4af",
        "original": "Tatoeba English-French sentence pairs as distributed by manythings.org/anki (fra.txt; per-line CC-BY 2.0 FR attribution retained)",
        "license": "CC-BY 2.0 (France), Tatoeba",
        "files": {"data/fra.txt": "780b72d9ff0e7c7bfdfad2fadb2c7c253df1103ef90bcb95996e60eef2096294"},
    },
    "cranfield": {
        "repo": "https://github.com/oussbenk/cranfield-trec-dataset",
        "commit": "1208e6edfb6cb2527b2c44398d3d8fefd3249144",
        "original": "Cranfield collection (Cleverdon, 1967): 1,400 aeronautics abstracts, 225 queries, graded relevance judgments, in TREC format",
        "license": "Public research test collection",
        "files": {
            "cran.all.1400.xml": "369eb64e59d855b62463832f1338f471cede578571ee7fb33e3592a2a138ff47",
            "cran.qry.xml": "b609a59e980857ba59d098f33433822a5c200bcf6836a320babf2b1a5e7545eb",
            "cranqrel.trec.txt": "98a13b4913d61a02690725aee7ac4f6a1979c13fc9088ad9b4a81be58b1a6f11",
        },
    },
    "cisi": {
        "repo": "https://github.com/PouyaGhahramanian/CISI",
        "commit": "99f48f2fc989fdb5c897b064b1b463d67a450cb0",
        "original": "CISI test collection (Centre for Inventions and Scientific Information; Glasgow IR group distribution): 1,460 information-science abstracts, 112 queries",
        "license": "Public research test collection",
        "files": {
            "documents.csv": "fcb0905fb66c8cb6e8e6632daf0227226115c58ac502956adb4fece61727f5ad",
            "queries.csv": "5c653e3d0188cbffd129ed9ed93e64086816780d30f6b3524148617329256dbf",
            "ground_truth.csv": "f362438a44d271ea6c9836dd147e114e98cf26e4bbe48caf1a5a8169025edbab",
        },
    },
    "asrs_uas": {
        "repo": "https://github.com/mikehickey2/uas_asrs_curated",
        "commit": "a7933ddc80f20423557fbf1940c26b2afe19b4df",
        "original": "NASA Aviation Safety Reporting System curated UAS/drone encounter reports (50 reports, ASRS export); NASA ASRS data are U.S. Government works",
        "license": "ASRS records: U.S. Government public data; mirror code under PolyForm Noncommercial 1.0.0 (code not reused)",
        "files": {"data/asrs_uas_reports_clean.csv": "03e4bdf4b5f2a624823d15543c2fa67af8916efc3eafea6e4c4e11d2378484c0"},
    },
    "uci_sentiment": {
        "repo": "https://github.com/ctc316/uci-sentiment_labelled_sentences",
        "commit": "b8411a53bfaf71dffbcbf3d5e1549d5c0c60ed3a",
        "original": "UCI 'Sentiment Labelled Sentences' (Kotzias et al., KDD 2015): imdb_labelled.txt, IMDb review sentences with binary labels",
        "license": "UCI Machine Learning Repository, CC BY 4.0",
        "files": {"data/imdb_labelled.txt": "aef2e49e3da25714d61175e3a6e68eeef74a20a2f914318dc3be9947ea86512d"},
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, spec: dict, root: Path) -> None:
    dest = root / name
    if not (dest / ".git").exists():
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "remote", "add", "origin", spec["repo"]], check=True)
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
    subprocess.run(["git", "-C", str(dest), "fetch", "-q", "--depth", "1", "origin", spec["commit"]], check=True, env=env)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", spec["commit"]], check=True, env=env)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("NLP1_DATA", str(Path.home() / "nlp1_data")))
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    root = Path(args.root).expanduser()
    report, ok = {}, True
    for name, spec in SOURCES.items():
        if args.only and name not in args.only:
            continue
        fetch(name, spec, root)
        for rel, digest in spec["files"].items():
            got = sha256(root / name / rel)
            match = got == digest
            ok &= match
            report[f"{name}/{rel}"] = {"sha256": got, "verified": match}
            print(f"{'OK ' if match else 'BAD'} {name}/{rel}")
    (root / "acquisition_report.json").write_text(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
