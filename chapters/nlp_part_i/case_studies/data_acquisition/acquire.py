"""Acquire and verify every real dataset used by the NLP Part I (Chapter 8) case studies.

Each dataset is fetched from a public GitHub mirror pinned to an exact commit, or from a
fixed URL (NOAA Ocean Exploration, Hugging Face at a pinned revision), and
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
import urllib.request
import zipfile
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


URL_SOURCES = {
    # NOAA Ocean Exploration, Okeanos Explorer ROV dive annotations (SeaTube event logs) for EX2306 (training)
    # and EX2205 (external test), plus the EX2205 DIVE01 ancillary data used for the 1 Hz depth track.
    # US Government work, public domain. IMDb: Maas et al. (2011), via Hugging Face stanfordnlp/imdb at a pinned revision.
    "noaa_okeanos/ex2306/EX2306_DIVE01_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE01_ANNOTATIONS.csv",
        "bd95527e1d5bdaff60cd677a8b5b9766c7afdf1f5aba984849c32d72b0e24069"),
    "noaa_okeanos/ex2306/EX2306_DIVE02_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE02_ANNOTATIONS.csv",
        "e0bc7ace58790009373b6261307423c40db776d34e3b5fe2b9d33067c2fccdaa"),
    "noaa_okeanos/ex2306/EX2306_DIVE03_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE03_ANNOTATIONS.csv",
        "6430652af9ef107e60df83a871244c62da9cbfe460568f079f2dcebbdc8510a2"),
    "noaa_okeanos/ex2306/EX2306_DIVE04_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE04_ANNOTATIONS.csv",
        "71ba13e8dd7ebd41836f6b84ef90c49531259c43e9c883732f59fee7871611be"),
    "noaa_okeanos/ex2306/EX2306_DIVE05_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE05_ANNOTATIONS.csv",
        "1487bb74ac063b8b09e934e4482289f0fd220757c3c0ec010bf68fb428710914"),
    "noaa_okeanos/ex2306/EX2306_DIVE06_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE06_ANNOTATIONS.csv",
        "4a6eb27c62a653f73a771bda48e40bd554cdd6adef60af99263542a711912573"),
    "noaa_okeanos/ex2306/EX2306_DIVE07_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE07_ANNOTATIONS.csv",
        "050330cffbeb49273b10459a88228ca1abb8b78bf71c069fc03b93051f241568"),
    "noaa_okeanos/ex2306/EX2306_DIVE08_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE08_ANNOTATIONS.csv",
        "3b99924a37630c7680a6b030e021f070ba45ddc14cc2da46fdccc7c950166331"),
    "noaa_okeanos/ex2306/EX2306_DIVE09_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE09_ANNOTATIONS.csv",
        "e86c3d6730d44fff84481d3140606f527688efde7c165076e9b78d7f7bec2f05"),
    "noaa_okeanos/ex2306/EX2306_DIVE10_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE10_ANNOTATIONS.csv",
        "fb328fc30f66efbf099a6f94b21f0fe5f306be9aa7325b6195a8c15e58b3d697"),
    "noaa_okeanos/ex2306/EX2306_DIVE11_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE11_ANNOTATIONS.csv",
        "4a3a371174740e06e0700cab62ea39a31960267a9ffc3b6959675e2bc64fbfb0"),
    "noaa_okeanos/ex2306/EX2306_DIVE12_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE12_ANNOTATIONS.csv",
        "43a2107e13123ead22097c9cff4088fe7b9e66217cf8bc6500cda1e487705880"),
    "noaa_okeanos/ex2306/EX2306_DIVE13_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE13_ANNOTATIONS.csv",
        "b443633188fd38e42edcb2842256dcfeeba741f481152582f1027a2eb0f52aeb"),
    "noaa_okeanos/ex2306/EX2306_DIVE14_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE14_ANNOTATIONS.csv",
        "3846ed7739e287596fd5da7c6348768999d4ff6962b9e83b95f9778a335a5e02"),
    "noaa_okeanos/ex2306/EX2306_DIVE15_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE15_ANNOTATIONS.csv",
        "be18eab120feaa7dac2488a5a3ad3e8e4d563c2fa84a57282f3ca8c683f640e3"),
    "noaa_okeanos/ex2306/EX2306_DIVE16_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE16_ANNOTATIONS.csv",
        "94c95e23e5b6b52b803d8a359872a64213e3294659987ed0cce6edda252cbee9"),
    "noaa_okeanos/ex2306/EX2306_DIVE17_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE17_ANNOTATIONS.csv",
        "33939175a1f47e84d946875d7bad400aebad83d5a067b4ae804a916e4054ece3"),
    "noaa_okeanos/ex2306/EX2306_DIVE18_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE18_ANNOTATIONS.csv",
        "1380348471ae05e40239650eb68c207bf9b5d982624d07f71391a9b5b069b288"),
    "noaa_okeanos/ex2306/EX2306_DIVE19_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2306/Eventlogs/EX2306_DIVE19_ANNOTATIONS.csv",
        "84cd35c218455a864532c0f917df07a8c072ff54a4797fe694790edbbb8718ac"),
    "noaa_okeanos/ex2205/EX2205_DIVE01_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2205/Eventlogs/EX2205_DIVE01_ANNOTATIONS.csv",
        "511071ec104585dbc19705da43ec086283e5801a78df8a74c4489692b29f33b8"),
    "noaa_okeanos/ex2205/EX2205_DIVE02_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2205/Eventlogs/EX2205_DIVE02_ANNOTATIONS.csv",
        "f94bf867068f96249d41b1919cddf4417128d0f65c20475dfa56feb31379a060"),
    "noaa_okeanos/ex2205/EX2205_DIVE03_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2205/Eventlogs/EX2205_DIVE03_ANNOTATIONS.csv",
        "85d8231a4d5a9e522dff684b3a15214638436218d59ad5609a5204255b6d15dd"),
    "noaa_okeanos/ex2205/EX2205_DIVE04_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2205/Eventlogs/EX2205_DIVE04_ANNOTATIONS.csv",
        "a1b15f23f27ee9b3b95fbdecc577ba8aea68e39b9341ff02e08c59cccc2d5c6d"),
    "noaa_okeanos/ex2205/EX2205_DIVE05_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2205/Eventlogs/EX2205_DIVE05_ANNOTATIONS.csv",
        "2c41c60d38a983bc8f7ae5c9ba8e5a27504b23be9bf6820ac6a9def4a13ff9e0"),
    "noaa_okeanos/ex2205/EX2205_DIVE06_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2205/Eventlogs/EX2205_DIVE06_ANNOTATIONS.csv",
        "b9d7dba92795da56a3e9e058842385bc640e90b8bf85c93d0f2a19a9d42f6461"),
    "noaa_okeanos/ex2205/EX2205_DIVE07_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2205/Eventlogs/EX2205_DIVE07_ANNOTATIONS.csv",
        "83e04b5226acc02067107c63134c296dd7ed876572abca02ab7a74af79b219bf"),
    "noaa_okeanos/ex2205/EX2205_DIVE08_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2205/Eventlogs/EX2205_DIVE08_ANNOTATIONS.csv",
        "965d9b3e7ea5ef1cc9d7c524e99076982711274622f5982458bc0f8911632f59"),
    "noaa_okeanos/ex2205/EX2205_DIVE09_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2205/Eventlogs/EX2205_DIVE09_ANNOTATIONS.csv",
        "08604785139a530de491d7d48410ab1c953d1606bc3f4661f2beb3f7cdf96b13"),
    "noaa_okeanos/ex2205/EX2205_DIVE10_ANNOTATIONS.csv": ("https://oer.hpc.msstate.edu/okeanos/ex2205/Eventlogs/EX2205_DIVE10_ANNOTATIONS.csv",
        "7799354429b5257a6413cd10345cdc2cb06cd1c72503a09fd81c7b175772c6a4"),
    "noaa_okeanos/ex2205_dive01_anc.zip": ("https://oer.hpc.msstate.edu/okeanos/ex2205/ex2205-DIVE01-ancillary-data.zip",
        "f59e8afd93c03bbf4b39c959142fc962c6072bb27e26aff39f1c9b6395c16020"),
    "imdb/train.parquet": ("https://huggingface.co/datasets/stanfordnlp/imdb/resolve/e6281661ce1c48d982bc483cf8a173c1bbeb5d31/plain_text/train-00000-of-00001.parquet",
        "db47d16b5c297cc0dd625e519c81319c24c9149e70e8496de5475f6fa928342c"),
    "imdb/test.parquet": ("https://huggingface.co/datasets/stanfordnlp/imdb/resolve/e6281661ce1c48d982bc483cf8a173c1bbeb5d31/plain_text/test-00000-of-00001.parquet",
        "b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da"),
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
    for rel, (url, digest) in URL_SOURCES.items():
        if args.only and rel.split("/")[0] not in args.only:
            continue
        path = root / rel
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, path)
        if rel.endswith("_anc.zip"):
            with zipfile.ZipFile(path) as z:
                z.extractall(path.parent / "ex2205_dive01")
        got = sha256(path)
        match = got == digest
        ok &= match
        report[rel] = {"url": url, "sha256": got, "verified": match}
        print(f"{'OK ' if match else 'BAD'} {rel}")
    (root / "acquisition_report.json").write_text(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
