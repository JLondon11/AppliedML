"""Generate LaTeX result macros, tables, and figure copies for Chapter 8 from committed experiment outputs.

Every number printed in a Chapter 8 application or case study is read here from
chapters/nlp_part_i/case_studies/<unit>/results/metrics.json and emitted as
  \\Res{<unit>}{<key>}            (generated/results_macros.tex)
  generated/tab_<unit>.tex       (booktabs tables, row-level provenance in captions)
Figures are copied from case_studies/<unit>/figures/*.pdf to Figures/.
Run from this directory after the experiments:  python generate_results_tex.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
CS = HERE.parent / "case_studies"
GEN = HERE / "generated"
GEN.mkdir(exist_ok=True)
macros: list[str] = []


def J(unit):
    return json.loads((CS / unit / "results" / "metrics.json").read_text())


def f(x, d=3):
    return f"{x:.{d}f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def put(unit, key, val):
    macros.append(f"\\expandafter\\def\\csname res@{unit}@{key}\\endcsname{{{val}}}")


def ci(c, d=3):
    return f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"


def table(unit, caption, label, cols, header, rows, note=None):
    body = [f"\\begin{{table}}[tbp]", "\\centering\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
            f"\\begin{{tabular}}{{{cols}}}", "\\toprule", header + " \\\\", "\\midrule"]
    body += [" & ".join(r) + " \\\\" for r in rows]
    body += ["\\bottomrule", "\\end{tabular}"]
    if note:
        body += [f"\\par\\smallskip\\parbox{{0.95\\linewidth}}{{\\footnotesize {note}}}"]
    body += ["\\end{table}"]
    (GEN / f"tab_{unit}.tex").write_text("\n".join(body) + "\n")


REPO = "\\url{https://github.com/JLondon11/AppliedML/tree/main/chapters/nlp_part_i/case_studies/"


def u01():
    m = J("u01_djia_news"); s = m["split_sizes"]; M = m["metrics"]
    for k, v in s.items():
        put("u01", k, f"{v:,}")
    put("u01", "testpos", pct(m["test_positive_rate"]))
    for name, key in (("Majority class", "maj"), ("Label persistence", "pers"), ("TF-IDF + LR", "tfidf"), ("CNN-LSTM", "cnn")):
        put("u01", f"{key}_acc", f(M[name]["accuracy"])); put("u01", f"{key}_accci", ci(M[name]["accuracy_ci95"]))
        if "auc" in M[name]:
            put("u01", f"{key}_auc", f(M[name]["auc"])); put("u01", f"{key}_aucci", ci(M[name]["auc_ci95"]))
    rows = [[n, f(M[n]["accuracy"]), ci(M[n]["accuracy_ci95"]), f(M[n]["auc"]) if "auc" in M[n] else "--", ci(M[n]["auc_ci95"]) if "auc" in M[n] else "--"]
            for n in ("Majority class", "Label persistence", "TF-IDF + LR", "CNN-LSTM")]
    rows = [[r[0].replace("TF-IDF", "TF--IDF").replace("CNN-LSTM", "CNN--LSTM")] + r[1:] for r in rows]
    table("u01", f"Next-day DJIA direction on the official test period (2015-01-02 to 2016-07-01, $n={s['test']}$ trading days) for the Kaggle Daily News for Stock Market Prediction dataset \\cite{{Sun:2016DJIA}}. New experimental results produced by the companion code; 95\\% moving-block bootstrap intervals (block = 10 trading days).",
          "tab:dowjones_compare", "@{}lcccc@{}", "System & Accuracy & 95\\% CI & ROC AUC & 95\\% CI", rows)


def u02():
    m = J("u02_glove_cisi"); S = m["summary"]; T = m["paired_tests"]
    put("u02", "docs", f"{m['documents']:,}"); put("u02", "queries", m["queries_evaluated"]); put("u02", "relpairs", f"{m['relevant_pairs']:,}")
    put("u02", "vocab", f"{m['glove']['vocab']:,}"); put("u02", "pairs", f"{m['glove']['nonzero_pairs']:,}")
    keys = {"TF-IDF": "tfidf", "BM25": "bm", "Word2Vec (SGNS)": "wv", "GloVe": "glove", "BM25 + GloVe (RRF)": "rrf"}
    for n, k in keys.items():
        for met, mk in (("AP", "map"), ("nDCG@10", "ndcg"), ("P@10", "p")):
            put("u02", f"{k}_{mk}", f(S[n][met]["mean"])); put("u02", f"{k}_{mk}ci", ci(S[n][met]["ci95"]))
    put("u02", "glove_wv_diff", f(T["GloVe vs Word2Vec (SGNS) (AP)"]["mean_diff"]))
    put("u02", "rrf_bm_p", f(T["BM25 + GloVe (RRF) vs BM25 (AP)"]["p_paired_bootstrap"], 2))
    rows = [[n.replace("TF-IDF", "TF--IDF").replace("Word2Vec (SGNS)", "Word2Vec skip-gram").replace(" (RRF)", " (RRF)"),
             f(S[n]["AP"]["mean"]), ci(S[n]["AP"]["ci95"]), f(S[n]["nDCG@10"]["mean"]), f(S[n]["P@10"]["mean"])] for n in keys]
    table("u02", f"Retrieval effectiveness on the CISI test collection ({m['documents']:,} abstracts, {m['queries_evaluated']} judged queries). New experimental results; embeddings trained on the CISI abstracts only; 95\\% bootstrap intervals over queries. Collection: CISI \\cite{{CISI:collection}}; GloVe objective \\cite{{Pennington:2014}}; skip-gram \\cite{{Mikolov:2013}}.",
          "tab:glove_comparison", "@{}lcccc@{}", "System & MAP & 95\\% CI & nDCG@10 & P@10", rows)


def u03():
    m = J("u03_fasttext_ncbi_rare"); R = m["results"]; E = m["embedding_corpus"]
    put("u03", "corpus_docs", f"{E['sentences_or_abstracts']:,}"); put("u03", "corpus_tokens", f"{E['tokens']:,}"); put("u03", "corpus_types", f"{E['types']:,}")
    put("u03", "mentions", m["test_gold_mentions"])
    for n, k in (("Word2Vec", "wv"), ("fastText", "ft")):
        put("u03", f"{k}_f1", f(R[n]["f1"])); put("u03", f"{k}_f1ci", ci(R[n]["f1_ci95"]))
        put("u03", f"{k}_p", f(R[n]["precision"])); put("u03", f"{k}_r", f(R[n]["recall"]))
        for b, bk in (("0 (OOV)", "oov"), ("1-4", "rare"), ("5-19", "mid"), ("20+", "freq")):
            put("u03", f"{k}_{bk}", f(R[n]["recall_by_rarity"][b]["recall"]))
    for b, bk in (("0 (OOV)", "oov"), ("1-4", "rare"), ("5-19", "mid"), ("20+", "freq")):
        put("u03", f"n_{bk}", R["Word2Vec"]["recall_by_rarity"][b]["n"])
    rt = m["rare_stratum_test"]
    put("u03", "rare_n", rt["n"]); put("u03", "rare_gain", pct(rt["fastText_minus_Word2Vec_recall"])); put("u03", "rare_p", f(rt["p_paired_bootstrap"], 4))
    rows = []
    for b in ("0 (OOV)", "1-4", "5-19", "20+"):
        w, ft = R["Word2Vec"]["recall_by_rarity"][b], R["fastText"]["recall_by_rarity"][b]
        rows.append([b.replace("-", "--"), str(w["n"]), f"{f(w['recall'])} {ci(w['ci95'], 2)}", f"{f(ft['recall'])} {ci(ft['ci95'], 2)}"])
    rows.append(["All (span F1)", str(m["test_gold_mentions"]), f"{f(R['Word2Vec']['f1'])} {ci(R['Word2Vec']['f1_ci95'], 2)}", f"{f(R['fastText']['f1'])} {ci(R['fastText']['f1_ci95'], 2)}"])
    table("u03", "NCBI Disease test-mention recall stratified by the minimum embedding-corpus frequency of the mention's tokens, and overall span F1, for identically trained Word2Vec and fastText skip-gram embeddings feeding the same tagger. New experimental results; NCBI Disease Corpus \\cite{Dogan:2014}; fastText \\cite{Bojanowski:2017}. Brackets: 95\\% bootstrap intervals.",
          "tab:fasttext_comparison", "@{}lccc@{}", "Min.\\ token frequency & Mentions & Word2Vec recall & fastText recall", rows)


def u04():
    m = J("u04_imdb_bert"); F = m["full_data_reference"]; B = m["matched_budget"]; R = B["results"]
    for k in ("train", "valid", "test"):
        put("u04", f"mb_{k}", f"{B[k]:,}")
    put("u04", "full_tfidf_acc", f(F["TF-IDF + LR"]["accuracy"])); put("u04", "full_w2v_acc", f(F["Word2Vec mean + LR"]["accuracy"]))
    for n, k in (("TF-IDF + LR", "tfidf"), ("Word2Vec mean + LR", "wv"), ("BERT-mini fine-tuned", "bert")):
        put("u04", f"{k}_acc", f(R[n]["accuracy"])); put("u04", f"{k}_accci", ci(R[n]["accuracy_ci95"])); put("u04", f"{k}_ece", f(R[n]["ece_10bin"]))
        put("u04", f"{k}_f1", f(R[n]["macro_f1"]))
        for s in ("length_long", "negation_present", "negation_absent", "length_short"):
            put("u04", f"{k}_{s.replace('_', '')}", f(R[n]["accuracy_by_stratum"][s]))
    d = B["bert_minus_tfidf_accuracy"]; put("u04", "bt_diff", f(d["diff"])); put("u04", "bt_p", f(d["p_paired_bootstrap"], 3))
    rows = [["TF--IDF + LR", "25,000 / 25,000", f(F["TF-IDF + LR"]["accuracy"]), ci(F["TF-IDF + LR"]["accuracy_ci95"]), f(F["TF-IDF + LR"]["ece_10bin"])],
            ["Word2Vec mean + LR", "25,000 / 25,000", f(F["Word2Vec mean + LR"]["accuracy"]), ci(F["Word2Vec mean + LR"]["accuracy_ci95"]), f(F["Word2Vec mean + LR"]["ece_10bin"])]]
    for n, lab in (("TF-IDF + LR", "TF--IDF + LR"), ("Word2Vec mean + LR", "Word2Vec mean + LR"), ("BERT-mini fine-tuned", "BERT-mini (fine-tuned)")):
        rows.append([lab, f"{B['train']:,} / {B['test']:,}", f(R[n]["accuracy"]), ci(R[n]["accuracy_ci95"]), f(R[n]["ece_10bin"])])
    table("u04", "IMDb sentiment classification on official test reviews \\cite{Maas:2011}. Upper rows: full 25,000-review training split; lower rows: matched budget (identical 4,000 training and 2,000 test reviews). BERT-mini is \\texttt{google/bert\\_uncased\\_L-4\\_H-256\\_A-4} \\cite{Turc:2019} fine-tuned from the pretrained checkpoint \\cite{Devlin:2019}. New experimental results; 95\\% bootstrap CIs; ECE with 10 bins.",
          "tab:bert_imdb_comparison", "@{}llccc@{}", "Model & Train / test reviews & Accuracy & 95\\% CI & ECE", rows)


def u05():
    p = CS / "u05_bilstm_sentiment_uci" / "results" / "metrics.json"
    if not p.exists():
        return
    m = J("u05_bilstm_sentiment_uci"); I = m["results"]["in_domain"]; X = m["results"]["leave_one_source_out"]
    put("u05", "train", I["sizes"][0]); put("u05", "valid", I["sizes"][1]); put("u05", "test", I["sizes"][2])
    put("u05", "tfidf_acc", f(I["TF-IDF + LR"]["accuracy"])); put("u05", "tfidf_accci", ci(I["TF-IDF + LR"]["accuracy_ci95"]))
    put("u05", "bilstm_acc", f(I["BiLSTM"]["accuracy_mean"])); put("u05", "bilstm_sd", f(I["BiLSTM"]["accuracy_sd"]))
    rows = [["In-domain (all sources)", str(I["sizes"][2]), f(I["TF-IDF + LR"]["accuracy"]), f"{f(I['BiLSTM']['accuracy_mean'])} $\\pm$ {f(I['BiLSTM']['accuracy_sd'])}"]]
    for k, v in X.items():
        put("u05", f"x_{k.lower()}_tfidf", f(v["TF-IDF + LR"])); put("u05", f"x_{k.lower()}_bilstm", f(v["BiLSTM_mean"]))
        rows.append([f"Held-out source: {k}", str(v["n_test"]), f(v["TF-IDF + LR"]), f"{f(v['BiLSTM_mean'])} $\\pm$ {f(v['BiLSTM_sd'])}"])
    table("u05", "Sentence-level sentiment accuracy on the UCI Sentiment Labelled Sentences \\cite{Kotzias:2015}. BiLSTM: mean $\\pm$ SD over three seeds. Leave-one-source-out rows train on the other two sources. New experimental results.",
          "tab:bilstm_sentiment", "@{}lccc@{}", "Protocol & Test sentences & TF--IDF + LR & BiLSTM", rows)


def u06():
    m = J("u06_ie_ncbi_crf"); C, D, S = m["crf_test"], m["dictionary_baseline_test"], m["sizes"]
    for k, v in S.items():
        put("u06", k, f"{v:,}")
    put("u06", "c1", m["selected"]["c1"]); put("u06", "c2", m["selected"]["c2"])
    for n, k in ((C, "crf"), (D, "dict")):
        for met in ("precision", "recall", "f1"):
            put("u06", f"{k}_{met}", f(n[met]))
        put("u06", f"{k}_f1ci", ci(n["f1_ci95"])); put("u06", f"{k}_tp", n["tp"]); put("u06", f"{k}_fp", n["fp"]); put("u06", f"{k}_fn", n["fn"])
    rows = [[lab, f(n["precision"]), f(n["recall"]), f(n["f1"]), ci(n["f1_ci95"]), str(n["tp"]), str(n["fp"]), str(n["fn"])]
            for lab, n in (("Training-mention dictionary", D), ("Linear-chain CRF", C))]
    table("u06", f"Disease-mention extraction on the official NCBI Disease test split ({S['test_sentences']} sentences, {S['test_gold_mentions']} mentions) \\cite{{Dogan:2014}}. Exact span match. New experimental results; CRF \\cite{{Lafferty:2001}} coefficients selected on the official development split; 95\\% bootstrap intervals over sentences.",
          "tab:ie_kg_metrics", "@{}lccccccc@{}", "System & Prec. & Rec. & F1 & 95\\% CI & TP & FP & FN", rows)


def u07():
    p = CS / "u07_translation_tatoeba" / "results" / "metrics.json"
    if not p.exists():
        return
    m = J("u07_translation_tatoeba"); M = m["metrics"]; S = m["sizes"]
    for k, v in S.items():
        put("u07", k, f"{v:,}")
    rows = []
    for n, k in (("Word lookup", "lookup"), ("LSTM seq2seq", "lstm"), ("LSTM + attention", "attn")):
        for b in (1, 2, 3, 4):
            put("u07", f"{k}_b{b}", f(M[n][f"BLEU-{b}"], 1))
        put("u07", f"{k}_chrf", f(M[n]["chrF"], 1)); put("u07", f"{k}_b4ci", ci(M[n]["BLEU-4_ci95"], 1))
        rows.append([n.replace("LSTM seq2seq", "LSTM encoder--decoder"), *[f(M[n][f"BLEU-{b}"], 1) for b in (1, 2, 3, 4)], ci(M[n]["BLEU-4_ci95"], 1), f(M[n]["chrF"], 1)])
    put("u07", "epoch_lstm", m["training"]["LSTM seq2seq"]); put("u07", "epoch_attn", m["training"]["LSTM + attention"])
    table("u07", f"English$\\rightarrow$French translation on {S['test']:,} held-out Tatoeba sentence pairs \\cite{{Tiedemann:2012}} (one reference each). Corpus BLEU-$n$ \\cite{{Papineni:2002}} and chrF \\cite{{Popovic:2015}} computed with sacreBLEU \\cite{{Post:2018}}, lowercased; 95\\% bootstrap interval for BLEU-4. New experimental results.",
          "tab:translation_comparison", "@{}lcccccc@{}", "System & BLEU-1 & BLEU-2 & BLEU-3 & BLEU-4 & BLEU-4 95\\% CI & chrF", rows)


def u08():
    m = J("u08_biomed_cdr_ner"); R = m["results"]; S = m["sizes"]; RS = m["recall_seen_unseen"]
    for k, v in S.items():
        put("u08", k, f"{v:,}")
    rows = []
    for sysn, k in (("Dictionary", "dict"), ("CRF", "crf")):
        for t in ("Chemical", "Disease", "Overall"):
            r = R[sysn][t]
            put("u08", f"{k}_{t.lower()}_f1", f(r["f1"])); put("u08", f"{k}_{t.lower()}_f1ci", ci(r["f1_ci95"]))
            put("u08", f"{k}_{t.lower()}_p", f(r["precision"])); put("u08", f"{k}_{t.lower()}_r", f(r["recall"]))
            rows.append([("Training dictionary" if k == "dict" else "Linear-chain CRF") if t == "Chemical" else "", t, f(r["precision"]), f(r["recall"]), f(r["f1"]), ci(r["f1_ci95"])])
    for key, v in RS.items():
        t, s = key.split("|")
        put("u08", f"{t.lower()}_{s}_n", f"{v['n']:,}"); put("u08", f"{t.lower()}_{s}_crf", pct(v["crf"])); put("u08", f"{t.lower()}_{s}_dict", pct(v["dictionary"]))
    table("u08", f"Chemical and disease mention recognition on the {S['dev_docs']} held-out BioCreative V CDR development abstracts ({S['dev_gold_mentions']:,} gold mentions) \\cite{{Li:2016}}. Exact character-span match. New experimental results; 95\\% bootstrap intervals over documents.",
          "tab:biomed_flagship_evidence", "@{}llcccc@{}", "System & Type & Prec. & Rec. & F1 & 95\\% CI", rows)


def u09():
    m = J("u09_uav_asrs"); R = m["retrieval"]; D = m["nmac_detection"]
    for n, k in (("TF-IDF", "tfidf"), ("BM25", "bm"), ("MiniLM dense", "mini"), ("BM25 + MiniLM (RRF)", "rrf"), ("Random (expected)", "rand")):
        put("u09", f"{k}_map", f(R[n]["AP"]["mean"])); put("u09", f"{k}_mapci", ci(R[n]["AP"]["ci95"])); put("u09", f"{k}_p5", f(R[n]["P@5"]["mean"]))
    put("u09", "nmac_pos", D["positives"]); put("u09", "nmac_n", D["n"])
    for n, k in (("TF-IDF + LR", "tfidf"), ("MiniLM + LR", "mini"), ("Keyword rule", "rule")):
        put("u09", f"det_{k}_auc", f(D["results"][n]["auc"], 2)); put("u09", f"det_{k}_aucci", ci(D["results"][n]["auc_ci95"], 2)); put("u09", f"det_{k}_acc", f(D["results"][n]["accuracy@0.5"], 2))
    rows = [[n.replace("TF-IDF", "TF--IDF").replace(" (expected)", " ranking (expected)"), f(R[n]["AP"]["mean"]), ci(R[n]["AP"]["ci95"]), f(R[n]["P@5"]["mean"])]
            for n in ("Random (expected)", "TF-IDF", "BM25", "MiniLM dense", "BM25 + MiniLM (RRF)")]
    table("u09", "Retrieval of NASA ASRS UAS encounter reports \\cite{NASA:ASRS} for ten analyst information needs; relevance is defined by ASRS analyst coding. New experimental results over 50 reports; 95\\% bootstrap intervals over the ten queries. MiniLM: \\texttt{all-MiniLM-L6-v2} \\cite{Reimers:2019}; BM25 \\cite{Robertson:2009}.",
          "tab:uav_ops_comparison", "@{}lccc@{}", "System & MAP & 95\\% CI & P@5", rows)
    rows2 = [[n.replace("TF-IDF", "TF--IDF"), f(D["results"][n]["auc"], 2), ci(D["results"][n]["auc_ci95"], 2), f(D["results"][n]["accuracy@0.5"], 2)]
             for n in ("Keyword rule", "TF-IDF + LR", "MiniLM + LR")]
    body = ["\\begin{table}[tbp]", "\\centering\\small",
            f"\\caption{{Near-mid-air-collision detection from ASRS narratives ({D['positives']} of {D['n']} reports coded \\enquote{{Conflict NMAC}}) \\cite{{NASA:ASRS}}, leave-one-report-out. New experimental results; 95\\% bootstrap intervals.}}",
            "\\label{tab:uav_flagship_evidence}", "\\begin{tabular}{@{}lccc@{}}", "\\toprule", "Detector & ROC AUC & 95\\% CI & Accuracy \\\\", "\\midrule"]
    body += [" & ".join(r) + " \\\\" for r in rows2] + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (GEN / "tab_u09b.tex").write_text("\n".join(body) + "\n")


def u10():
    m = J("u10_underwater_vehicle_noaa"); S = m["sizes"]; E = m["external_test_metrics"]; C = m["leave_dives_out_cv_EX2306"]
    for k in ("train_annotations", "test_annotations", "train_dives", "test_dives"):
        put("u10", k, f"{S[k]:,}")
    put("u10", "nclasses", len(S["classes"]))
    rows = []
    for n, k in (("Majority class", "maj"), ("Lexicon rules", "lex"), ("TF-IDF + LR", "tfidf"), ("MiniLM + LR", "mini")):
        put("u10", f"{k}_ext_f1", f(E[n]["macro_f1"])); put("u10", f"{k}_ext_f1ci", ci(E[n]["macro_f1_ci95"])); put("u10", f"{k}_ext_acc", f(E[n]["accuracy"]))
        cv = C.get(n)
        if cv:
            put("u10", f"{k}_cv_f1", f(cv["mean"])); put("u10", f"{k}_cv_sd", f(cv["sd"]))
        rows.append([n.replace("TF-IDF", "TF--IDF"), f"{f(cv['mean'])} $\\pm$ {f(cv['sd'])}" if cv else "--", f(E[n]["macro_f1"]), ci(E[n]["macro_f1_ci95"]), f(E[n]["accuracy"])])
    table("u10", f"Grounding of ROV dive annotations to phylum for NOAA Okeanos Explorer cruises \\cite{{NOAA:OER2023,NOAA:OER2022}}: leave-dives-out cross-validation within EX2306 ({S['train_dives']} dives, mean $\\pm$ SD over 5 folds) and external test on EX2205 ({S['test_annotations']} annotations, {S['test_dives']} dives). New experimental results; 95\\% bootstrap intervals.",
          "tab:auv_ops_comparison", "@{}lcccc@{}", "System & EX2306 CV macro-F1 & EX2205 macro-F1 & 95\\% CI & EX2205 acc.", rows)


def u11():
    m = J("u11_scilit_retrieval_cranfield"); S = m["summary"]; T = m["paired_tests"]
    put("u11", "docs", f"{m['documents']:,}"); put("u11", "queries", m["queries"]); put("u11", "relpairs", f"{m['relevant_pairs']:,}")
    keys = {"TF-IDF": "tfidf", "BM25": "bm", "LSA (200d)": "lsa", "fastText mean": "ft", "BM25 + fastText (RRF)": "rrf"}
    for n, k in keys.items():
        for met, mk in (("AP", "map"), ("nDCG@10", "ndcg"), ("R@10", "rten"), ("R@100", "rhund")):
            put("u11", f"{k}_{mk}", f(S[n][met]["mean"])); put("u11", f"{k}_{mk}ci", ci(S[n][met]["ci95"]))
    for key, short in (("fastText mean vs BM25 (AP)", "ftbm"), ("LSA (200d) vs BM25 (AP)", "lsabm"), ("BM25 + fastText (RRF) vs BM25 (AP)", "rrfbm"), ("BM25 vs TF-IDF (AP)", "bmtf")):
        t = T[key]; put("u11", f"{short}_diff", f(t["mean_diff"])); put("u11", f"{short}_p", f(t["p_paired_bootstrap"], 3))
        put("u11", f"{short}_wins", t["wins"]); put("u11", f"{short}_losses", t["losses"])
    fl = m["largest_fusion_losses"][0]
    put("u11", "worst_query", fl["query"].replace("&", "\\&")); put("u11", "worst_delta", f(fl["delta_AP"]))
    rows = [[n.replace("TF-IDF", "TF--IDF"), f(S[n]["AP"]["mean"]), ci(S[n]["AP"]["ci95"]), f(S[n]["nDCG@10"]["mean"]), f(S[n]["R@10"]["mean"]), f(S[n]["R@100"]["mean"])] for n in keys]
    table("u11", f"Retrieval on the Cranfield aeronautics collection ({m['documents']:,} abstracts, {m['queries']} queries, {m['relevant_pairs']:,} relevant pairs) \\cite{{Cleverdon:1967}}. New experimental results; dense models trained on the collection only; 95\\% bootstrap intervals over queries. RRF: reciprocal-rank fusion \\cite{{Cormack:2009}}.",
          "tab:scilit_models", "@{}lccccc@{}", "System & MAP & 95\\% CI & nDCG@10 & R@10 & R@100", rows)


def u12():
    m = J("u12_biomed_kg_cdr"); S = m["stages"]; B = m["baselines"]; G = m["graph"]
    put("u12", "trainpairs", f"{m['train_pairs']:,}"); put("u12", "trainpos", f"{m['train_positive_pairs']:,}"); put("u12", "thr", f(m["decision_threshold"], 2))
    put("u12", "normacc", pct(m["normalization_accuracy_on_detected_mentions"]["accuracy"])); put("u12", "normn", f"{m['normalization_accuracy_on_detected_mentions']['n']:,}")
    for k, v in G.items():
        put("u12", k.replace("_", ""), f"{v:,}")
    rows = []
    labels = {"1 mention detection (span F1)": ("Mentions (CRF)", "mention"), "2 normalized concepts (doc-level F1)": ("MeSH concepts (dictionary normalization)", "concept"),
              "3 relations, predicted entities": ("CID edges, predicted entities", "relpred"), "3 relations, gold entities": ("CID edges, gold entities", "relgold")}
    for key, (lab, k) in labels.items():
        r = S[key]
        put("u12", f"{k}_f1", f(r["f1"])); put("u12", f"{k}_f1ci", ci(r["ci95"]))
        if "precision" in r:
            put("u12", f"{k}_p", f(r["precision"])); put("u12", f"{k}_r", f(r["recall"]))
        rows.append([lab, f(r["precision"]) if "precision" in r else "--", f(r["recall"]) if "recall" in r else "--", f(r["f1"]), ci(r["ci95"])])
    for key, (lab, k) in {"document co-occurrence (gold entities)": ("Baseline: document co-occurrence", "cooc"), "sentence co-occurrence (gold entities)": ("Baseline: sentence co-occurrence", "sent")}.items():
        r = B[key]; put("u12", f"{k}_f1", f(r["f1"])); put("u12", f"{k}_p", f(r["precision"])); put("u12", f"{k}_r", f(r["recall"]))
        rows.append([lab, f(r["precision"]), f(r["recall"]), f(r["f1"]), ci(r["ci95"])])
    table("u12", "Stage-wise evaluation of the chemical-induced-disease knowledge-graph pipeline on 500 held-out BioCreative V CDR abstracts \\cite{Li:2016}. Co-occurrence baselines use gold entities. New experimental results; 95\\% bootstrap intervals over documents.",
          "tab:biomedical_kg_metrics", "@{}lcccc@{}", "Stage / system & Prec. & Rec. & F1 & 95\\% CI", rows)


for fn in (u01, u02, u03, u04, u05, u06, u07, u08, u09, u10, u11, u12):
    try:
        fn()
    except FileNotFoundError as e:
        print("skip", fn.__name__, e)
(GEN / "results_macros.tex").write_text("% Generated by generate_results_tex.py from case_studies/*/results/metrics.json. Do not edit.\n"
                                        "\\providecommand{\\Res}[2]{\\csname res@#1@#2\\endcsname}\n" + "\n".join(macros) + "\n")
for d in sorted(CS.glob("u*/figures")):
    for pdf in d.glob("*.pdf"):
        shutil.copy(pdf, HERE / "Figures" / pdf.name)
print(len(macros), "macros;", len(list(GEN.glob("tab_*.tex"))), "tables")
