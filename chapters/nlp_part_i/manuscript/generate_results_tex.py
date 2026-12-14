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
import pandas as pd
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
    ra = json.loads((CS / "u01_djia_news/results/rolling_analysis.json").read_text())
    put("u01", "roll_min", f(ra["rolling60_majority_min"], 2)); put("u01", "roll_max", f(ra["rolling60_majority_max"], 2))
    put("u01", "tfidf_differ", pct(ra["share_days_differing_from_majority"]["TF-IDF + LR"], 0)); put("u01", "cnn_differ", pct(ra["share_days_differing_from_majority"]["CNN-LSTM"], 0))
    rows = [[n, f(M[n]["accuracy"]), ci(M[n]["accuracy_ci95"]), f(M[n]["auc"]) if "auc" in M[n] else "--", ci(M[n]["auc_ci95"]) if "auc" in M[n] else "--"]
            for n in ("Majority class", "Label persistence", "TF-IDF + LR", "CNN-LSTM")]
    rows = [[r[0].replace("TF-IDF", "TF--IDF").replace("CNN-LSTM", "CNN--LSTM")] + r[1:] for r in rows]
    table("u01", f"Daily DJIA direction (same-day label) on the official test period (2015-01-02 to 2016-07-01, $n={s['test']}$ trading days) for the Kaggle Daily News for Stock Market Prediction dataset \\cite{{Sun:2016DJIA}}. New experimental results produced by the companion code; 95\\% moving-block bootstrap intervals (block = 10 trading days).",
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
    put("u02", "rrf_bm_diff", f(T["BM25 + GloVe (RRF) vs BM25 (AP)"]["mean_diff"]))
    put("u02", "bm_glove_diff", f(T["BM25 vs GloVe (AP)"]["mean_diff"]))
    import pandas as pd
    pq = pd.read_csv(CS / "u02_glove_cisi/results/per_query_metrics.csv")
    g = pq[pq.method == "GloVe"].set_index("query_id").AP
    w = pq[pq.method == "Word2Vec (SGNS)"].set_index("query_id").AP.loc[g.index]
    put("u02", "wv_wins", int((w > g).sum())); put("u02", "glove_wins", int((g > w).sum()))
    ql = json.loads((CS / "u02_glove_cisi/results/query_length_analysis.json").read_text())
    put("u02", "len_glove", f"{ql['median_len_glove_wins']:g}"); put("u02", "len_wv", f"{ql['median_len_word2vec_wins']:g}"); put("u02", "len_p", f(ql["p_value"], 2))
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
    import pandas as pd
    dm = pd.read_csv(CS / "u03_fasttext_ncbi_rare/results/test_mentions_by_rarity.csv")
    rr = dm[dm.min_token_freq <= 4]
    put("u03", "only_ft", int((rr.found_fastText & ~rr.found_Word2Vec).sum())); put("u03", "only_wv", int((~rr.found_fastText & rr.found_Word2Vec).sum()))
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
    for n, k in (("TF-IDF + LR", "tfidf"), ("Word2Vec mean + LR", "wv"), ("BERT-mini fine-tuned", "bert")):
        (tn, fp), (fn, tp) = R[n]["confusion_matrix[[tn,fp],[fn,tp]]"]
        put("u04", f"{k}_negrec", f(tn / (tn + fp))); put("u04", f"{k}_posrec", f(tp / (tp + fn)))
        put("u04", f"{k}_lengthmedium", f(R[n]["accuracy_by_stratum"]["length_medium"]))
    put("u04", "cut1", f"{B['length_tertile_cutpoints_words'][0]:.0f}"); put("u04", "cut2", f"{B['length_tertile_cutpoints_words'][1]:.0f}")
    put("u04", "full_tfidf_ece", f(F["TF-IDF + LR"]["ece_10bin"])); put("u04", "full_tfidf_accci", ci(F["TF-IDF + LR"]["accuracy_ci95"]))
    ta = json.loads((CS / "u04_imdb_bert/results/truncation_analysis.json").read_text())
    put("u04", "words_kept", f"{round(ta['approx_words_kept_at_256'], -1):.0f}"); put("u04", "trunc_long", pct(ta["share_truncated_by_tertile"]["long"]))
    put("u04", "trunc_all", pct(ta["share_truncated_all"], 0)); put("u04", "words_neg", f"{ta['mean_words_negation']:.0f}"); put("u04", "words_noneg", f"{ta['mean_words_no_negation']:.0f}")
    put("u04", "neg_share", pct(ta["share_with_negation"], 0)); put("u04", "bert_topbin", f"{ta['confidence_bin_counts']['BERT-mini fine-tuned'][-1]:,}")
    put("u04", "tfidf_topbin", f"{ta['confidence_bin_counts']['TF-IDF + LR'][-1]:,}")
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
    vo = json.loads((CS / "u05_bilstm_sentiment_uci/results/vocabulary_overlap.json").read_text())
    put("u05", "medlen", f"{vo['median_tokens']:.0f}"); put("u05", "iqr", f"{vo['iqr_tokens'][0]:.0f}--{vo['iqr_tokens'][1]:.0f}")
    for k, v in vo["token_coverage_by_other_sources"].items():
        put("u05", f"cov_{k.lower()}", pct(v, 0))
    R = [json.loads(l) for l in open(CS / "u05_bilstm_sentiment_uci/results/occlusion_attributions.jsonl")]
    occ = lambda i, w: dict(zip(R[i]["tokens"], R[i]["occlusion_delta"]))[w]
    put("u05", "occ_melville_p", f(R[196]["p_positive"], 2)); put("u05", "occ_melville_best", f(occ(196, "best"), 2)); put("u05", "occ_melville_up", f(-occ(196, "up"), 2))
    put("u05", "occ_foreigner_not", f(-occ(241, "not"), 2)); put("u05", "occ_verygood_not", f(-occ(257, "not"), 2)); put("u05", "occ_verygood_good", f(occ(257, "good"), 2))
    mk = json.loads((CS / "u05_bilstm_sentiment_uci/results/masking_experiment.json").read_text())
    for k, short in (("packed_masked", "packed"), ("padded_masked", "padmask"), ("padded_unmasked", "padnomask")):
        put("u05", f"mask_{short}", f(mk["accuracy_mean"][k])); put("u05", f"mask_{short}_sd", f(mk["accuracy_sd"][k]))
    put("u05", "pad_share", pct(mk["padding_share_overall"], 0))
    put("u05", "pad_min", pct(min(mk["padding_share_per_batch"]), 0)); put("u05", "pad_max", pct(max(mk["padding_share_per_batch"]), 0))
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
    ea = json.loads((CS / "u06_ie_ncbi_crf/results/error_analysis.json").read_text())
    put("u06", "fp_boundary", ea["fp_overlapping_gold"]); put("u06", "apc_fp", ea["top_fp"].get("APC", 0)); put("u06", "fn_abbrev", pct(ea["fn_all_caps_abbrev_share"], 0))
    put("u06", "auto_in", ea["train_autosomal_inside_mention"]); put("u06", "auto_out", ea["train_autosomal_before_mention_outside"])
    put("u06", "unseen_rec", pct(ea["crf_recall_unseen_strings"])); put("u06", "unseen_n", ea["n_unseen_strings"]); put("u06", "seen_rec", pct(ea["crf_recall_seen_strings"]))
    put("u06", "dict_size", f"{m['dictionary_size']:,}"); put("u06", "devel_f1", f(m["selected"]["devel_f1"]))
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
    for n, k in (("Word lookup", "lookup"), ("LSTM seq2seq", "lstm"), ("LSTM + attention", "attn")):
        for b, v in M[n]["BLEU-4_by_source_length"].items():
            put("u07", f"{k}_len{b.replace('-', '').replace('+', 'p')}", f(v["bleu"], 1))
    for b, v in M["Word lookup"]["BLEU-4_by_source_length"].items():
        put("u07", f"n_len{b.replace('-', '').replace('+', 'p')}", v["n"])
    oa = json.loads((CS / "u07_translation_tatoeba/results/output_analysis.json").read_text())
    put("u07", "ref_in_train", pct(oa["reference_in_training_targets"], 1))
    for n, k in (("Word lookup", "lookup"), ("LSTM seq2seq", "lstm"), ("LSTM + attention", "attn")):
        o = oa["systems"][n]
        put("u07", f"{k}_em", pct(o["exact_match"], 1)); put("u07", f"{k}_copy", pct(o["output_in_training_targets"], 1))
        put("u07", f"{k}_lenratio", f(o["length_ratio"], 2))
        for b, v in o["exact_match_by_length"].items():
            put("u07", f"{k}_em{b.replace('-', '').replace('+', 'p')}", pct(v, 0))
    H = pd.read_csv(CS / "u07_translation_tatoeba/results/training_history.csv")
    for n, k in (("LSTM seq2seq", "lstm"), ("LSTM + attention", "attn")):
        g = H[H.model == n]; b = g.loc[g.valid_loss.idxmin()]
        put("u07", f"{k}_bestval", f(b.valid_loss, 2)); put("u07", f"{k}_besttrain", f(b.train_loss, 2))
        put("u07", f"{k}_lasttrain", f(g.train_loss.iloc[-1], 2)); put("u07", f"{k}_lastepoch", int(g.epoch.iloc[-1]))
    fa = json.loads((CS / "u07_translation_tatoeba/results/figure_attention_example.json").read_text())
    put("u07", "fig_src", " ".join(fa["src"])); put("u07", "fig_hyp", " ".join(fa["hyp"]))
    esc = lambda t: str(t).replace("&", "\\&").replace("%", "\\%").replace("$", "\\$").replace("#", "\\#").replace("_", "\\_")
    lines = ["\\begin{table}[tbp]", "\\centering\\small",
             "\\caption{Three held-out Tatoeba test sentences and the output of each system, one from each of three source-length groups. The sentences are the first of four drawn per group with a fixed seed in \\texttt{output\\_analysis.py}; they were not chosen by hand. New experimental results.}",
             "\\label{tab:translation_examples}", "\\begin{tabularx}{\\linewidth}{@{}lX@{}}", "\\toprule"]
    for j, b in enumerate(("1-4", "7-8", "9+")):
        e = oa["examples"][b][0]
        if j:
            lines.append("\\midrule")
        for lab, key in (("Source", "source"), ("Reference", "reference"), ("Word lookup", "Word lookup"),
                         ("LSTM (fixed context)", "LSTM seq2seq"), ("LSTM + attention", "LSTM + attention")):
            lines.append(f"{'\\textit{' + lab + '}' if key in ('source', 'reference') else lab} & {esc(e[key])} \\\\")
    lines += ["\\bottomrule", "\\end{tabularx}", "\\end{table}"]
    (GEN / "tab_u07_examples.tex").write_text("\n".join(lines) + "\n")
    table("u07", f"English$\\rightarrow$French translation on {S['test']:,} held-out Tatoeba sentence pairs \\cite{{Tiedemann:2012}} (one reference each). Corpus BLEU-$n$ \\cite{{Papineni:2002}} and chrF \\cite{{Popovic:2015}} computed with sacreBLEU \\cite{{Post:2018}}, lowercased; 95\\% bootstrap interval for BLEU-4. New experimental results.",
          "tab:translation_comparison", "@{}lcccccc@{}", "System & BLEU-1 & BLEU-2 & BLEU-3 & BLEU-4 & BLEU-4 95\\% CI & chrF", rows)


def u08():
    m = J("u08_biomed_cdr_ner"); R = m["results"]; S = m["sizes"]; RS = m["recall_seen_unseen"]
    put("u08", "c1", m["selected"]["c1"]); put("u08", "c2", m["selected"]["c2"])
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
    da = json.loads((CS / "u08_biomed_cdr_ner/results/dictionary_error_analysis.json").read_text())
    put("u08", "dict_chem_fp", f"{da['dictionary_chemical_fp']:,}"); put("u08", "fp_short", pct(da["share_fp_le4_chars"], 0))
    for k in ("mg", "be", "no"):
        put("u08", f"fp_{k}", da["top_chemical_fp"][k])
    put("u08", "words_chem", f"{da['mean_words']['Chemical']:.2f}"); put("u08", "words_dis", f"{da['mean_words']['Disease']:.2f}")
    table("u08", f"Chemical and disease mention recognition on the {S['dev_docs']} held-out BioCreative V CDR development abstracts ({S['dev_gold_mentions']:,} gold mentions) \\cite{{Li:2016}}. Exact character-span match. New experimental results; 95\\% bootstrap intervals over documents.",
          "tab:biomed_flagship_evidence", "@{}llcccc@{}", "System & Type & Prec. & Rec. & F1 & 95\\% CI", rows)


def u09():
    m = J("u09_uav_asrs"); R = m["retrieval"]; D = m["nmac_detection"]
    for n, k in (("TF-IDF", "tfidf"), ("BM25", "bm"), ("MiniLM dense", "mini"), ("BM25 + MiniLM (RRF)", "rrf"), ("Random (expected)", "rand")):
        put("u09", f"{k}_map", f(R[n]["AP"]["mean"])); put("u09", f"{k}_mapci", ci(R[n]["AP"]["ci95"])); put("u09", f"{k}_p5", f(R[n]["P@5"]["mean"]))
    import pandas as pd
    pq = pd.read_csv(CS / "u09_uav_asrs/results/retrieval_per_query.csv")
    short = {"Conflict NMAC": "nmac", "Conflict Airborne Conflict": "conflict", "Flight Crew Took Evasive Action": "evasive", "Aircraft Aircraft Damaged": "damaged",
             "Loss Of Aircraft Control|Lost Link": "lostlink", "Aircraft Equipment Problem": "equip", "Software and Automation": "software", "Weather": "weather",
             "Final Approach": "final", "Flight Crew Requested ATC Assistance": "atc"}
    for r in pq.itertuples():
        k = {"TF-IDF": "tfidf", "BM25": "bm", "MiniLM dense": "mini", "BM25 + MiniLM (RRF)": "rrf", "Random (expected)": "rand"}[r.method]
        put("u09", f"q_{short[r.asrs_code]}_{k}", f(r.AP, 2)); put("u09", f"q_{short[r.asrs_code]}_n", r.n_relevant)
    ta = json.loads((CS / "u09_uav_asrs/results/text_analysis.json").read_text())
    for k in ("evasive_reports", "evasive_reports_with_maneuver_words", "other_reports_with_evasive_words", "atc_reports", "atc_reports_mentioning_controller"):
        put("u09", k.replace("_", ""), ta[k])
    put("u09", "ctrlshare", pct(ta["share_all_reports_mentioning_controller"], 0)); put("u09", "ruletpr", f(ta["keyword_rule_tpr"], 2)); put("u09", "rulefpr", f(ta["keyword_rule_fpr"], 2))
    put("u09", "distnmac", pct(ta["nmac_with_stated_distance"], 0)); put("u09", "distnon", pct(ta["non_nmac_with_stated_distance"], 0))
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
    st = json.loads((CS / "u10_underwater_vehicle_noaa/results/annotation_style_analysis.json").read_text())
    for c in ("EX2306", "EX2205"):
        put("u10", f"{c.lower()}_names", pct(st[c]["share_naming_group"], 0)); put("u10", f"{c.lower()}_short", pct(st[c]["share_le2_words"], 0))
        put("u10", f"{c.lower()}_medwords", f"{st[c]['median_words']:.0f}")
    for c, v in st["EX2205_by_class_naming_share"].items():
        put("u10", f"names_{c.lower()}", pct(v, 0))
    put("u10", "true_cnid", pct(st["EX2205_true_share_cnidaria"], 0))
    for n, k in (("TF-IDF + LR", "tfidf"), ("Lexicon rules", "lex"), ("MiniLM + LR", "mini")):
        put("u10", f"{k}_drop", f(C[n]["mean"] - E[n]["macro_f1"], 2))
    import pandas as pd
    pr = pd.read_csv(CS / "u10_underwater_vehicle_noaa/results/test_annotations_predictions.csv")
    d1 = pr[pr["Dive Name"].str.upper().str.startswith("EX2205_DIVE01")]
    put("u10", "dive01_n", len(d1)); put("u10", "dive01_correct", int((d1["TF-IDF + LR"] == d1.label).sum()))
    for c, v in S["train_class_counts"].items():
        put("u10", f"train_{c.lower()}", v)
    for c, v in S["test_class_counts"].items():
        put("u10", f"test_{c.lower()}", v)
    for n, k in (("TF-IDF + LR", "tfidf"), ("Lexicon rules", "lex"), ("MiniLM + LR", "mini")):
        for c, v in E[n]["per_class"].items():
            put("u10", f"{k}_f1_{c.lower()}", f(v["f1-score"], 2))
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
    import pandas as pd
    pq = pd.read_csv(CS / "u11_scilit_retrieval_cranfield/results/per_query_metrics.csv", dtype={"query_id": str})
    a = pq[pq.method == "BM25 + fastText (RRF)"].set_index("query_id").AP
    b = pq[pq.method == "BM25"].set_index("query_id").AP.loc[a.index]
    dd = a - b
    put("u11", "bm_med_wins", f(b[dd > 0].median(), 2)); put("u11", "bm_med_losses", f(b[dd < 0].median(), 2)); put("u11", "ties", int((dd == 0).sum()))
    losses = m["largest_fusion_losses"]
    put("u11", "loss_rel_max", max(x["n_relevant"] for x in losses[:5])); put("u11", "q_aerofoil_delta", f(losses[0]["delta_AP"], 2)); put("u11", "q_aerofoil_bm", f(losses[0]["bm25_AP"], 2))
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
    import pandas as pd
    e = pd.read_csv(CS / "u12_biomed_kg_cdr/results/dev_predicted_kg_edges.csv")
    put("u12", "text_edge_share", pct((e.chemical_mesh.str.startswith("TEXT") | e.disease_mesh.str.startswith("TEXT")).mean(), 0))
    put("u12", "pred_edges", f"{len(e):,}")
    ea = json.loads((CS / "u12_biomed_kg_cdr/results/error_analysis.json").read_text())
    for b, v in ea["relation_f1_by_n_chemicals"].items():
        key = {"1": "one", "2": "two", "3-4": "threefour", "5+": "fiveplus"}[b]
        put("u12", f"f1_{key}", f(v["f1"], 2)); put("u12", f"n_{key}", v["abstracts"])
    put("u12", "maxprec", f(ea["max_precision_recall_ge_0.1"], 2)); put("u12", "prec_r50", f(ea["precision_at_recall_0.5"], 2))
    put("u12", "lith_pmid", ea["example_lithium_ndi_pmids"][0])
    coef = dict(zip(m["feature_names"], m["coefficients"]))
    put("u12", "coef_top", f(coef["is_top_chemical"], 2)); put("u12", "coef_nchem", f(coef["log_chem_mentions"], 2)); put("u12", "coef_cue", f(coef["any_cue"], 2))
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


def corpus():
    c = json.loads((CS / "data_acquisition/corpus_statistics.json").read_text())
    n, d = c["ncbi"], c["cdr"]
    rows = [["NCBI Disease \\cite{Dogan:2014}", "Training", f"{n['train']['sentences']:,} sent.", f"{n['train']['mentions']:,} disease", "--"],
            ["", "Development", f"{n['devel']['sentences']:,} sent.", f"{n['devel']['mentions']:,} disease", "--"],
            ["", "Test", f"{n['test']['sentences']:,} sent.", f"{n['test']['mentions']:,} disease", "--"],
            ["BC5CDR \\cite{Li:2016}", "Training", f"{d['train']['abstracts']} abstr.", f"{d['train']['chemical']:,} chem.\\ / {d['train']['disease']:,} dis.", f"{d['train']['cid_relations']:,}"],
            ["", "Development", f"{d['devel']['abstracts']} abstr.", f"{d['devel']['chemical']:,} chem.\\ / {d['devel']['disease']:,} dis.", f"{d['devel']['cid_relations']:,}"]]
    for k, v in (("ncbi_train", n["train"]["mentions"]), ("cdr_train_chem", d["train"]["chemical"]), ("cdr_train_dis", d["train"]["disease"]), ("cdr_train_cid", d["train"]["cid_relations"]), ("cdr_dev_cid", d["devel"]["cid_relations"])):
        put("corpus", k, f"{v:,}")
    table("corpus", "Biomedical corpora used in this chapter's experiments, counted from the pinned releases by \\texttt{data\\_acquisition/corpus\\_statistics.py}. Counts agree with the statistics published with each corpus. CID: chemical-induced-disease relations, annotated at the document level.",
          "tab:nlp1_biomedical_eval_framework", "@{}lllll@{}", "Corpus & Split & Units & Entity mentions & CID relations", rows)


TF = HERE.parent / "theory_figures"


def theory():
    T = lambda n: json.loads((TF / "results" / f"{n}.json").read_text())
    g = T("embedding_geometry")
    put("tf", "geo_within", f(g["mean_cosine_within"], 2)); put("tf", "geo_between", f(g["mean_cosine_between"], 2))
    put("tf", "geo_nnsame", pct(g["nearest_neighbour_same_group"], 0))
    p = T("pca_projection")
    put("tf", "pca_n", f"{p['n_words']:,}"); put("tf", "pca_two", pct(p["cumulative_2"], 0)); put("tf", "pca_ten", pct(p["cumulative_10"], 0))
    put("tf", "pca_fifty", pct(p["cumulative_50"], 0))
    for k, v in p["neighbours_kept"].items():
        put("tf", f"pca_keep{k}", pct(v, 0))
    s_ = T("sampled_softmax")
    put("tf", "ss_vocab", f"{s_['vocab']:,}"); put("tf", "ss_exact", f(s_["exact_loss"], 2)); put("tf", "ss_draws", f"{s_['draws']:,}")
    for S, e in s_["estimates"].items():
        put("tf", f"ss_plain{S}", f(e["plain_mean"], 2)); put("tf", f"ss_corr{S}", f(e["corrected_mean"], 2)); put("tf", f"ss_corrsd{S}", f(e["corrected_sd"], 2))
    gf = T("glove_fit")
    put("tf", "gf_pairs", f"{gf['nonzero_pairs']:,}"); put("tf", "gf_vocab", f"{gf['vocab']:,}"); put("tf", "gf_r2", f(gf["weighted_r2"], 2))
    put("tf", "gf_small", pct(gf["share_pairs_count_below_1"], 0)); put("tf", "gf_smallweight", pct(gf["weight_share_of_pairs_below_1"], 0))
    ft = T("fasttext_oov")
    put("tf", "ft_unseen", ft["n_unseen_mention_words"]); put("tf", "ft_median", pct(ft["median_ngram_share"], 0))
    put("tf", "ft_most", pct(ft["share_words_with_most_ngrams_seen"], 0))
    bd = T("bilstm_directions")["sentences"]
    put("tf", "bd_p257", f(bd["257"]["p_positive"], 2)); put("tf", "bd_p196", f(bd["196"]["p_positive"], 2))
    tp = T("temperature")["results"]
    fa = tp["factual"]
    put("tf", "tmp_london_t1", pct(fa["top_probs"]["1.0"][0], 0)); put("tf", "tmp_london_t05", pct(fa["top_probs"]["0.5"][0], 0))
    put("tf", "tmp_paris_t1", f"{100 * fa['top_probs']['1.0'][fa['top_tokens'].index(' Paris')]:.1f}")
    put("tf", "tmp_ent_fact", f(fa["entropy_bits"]["1.0"], 1)); put("tf", "tmp_ent_open", f(tp["open-ended"]["entropy_bits"]["1.0"], 1))
    ie = T("ie_worked_example")
    put("tf", "ie_thr", f(ie["threshold"], 2))
    put("tf", "ie_ndi_score", f(max(e["score"] for e in ie["edges"] if "nephrogenic" in e["disease_mesh"]), 2))


for fn in (corpus, theory, u01, u02, u03, u04, u05, u06, u07, u08, u09, u10, u11, u12):
    try:
        fn()
    except FileNotFoundError as e:
        print("skip", fn.__name__, e)
(GEN / "results_macros.tex").write_text("% Generated by generate_results_tex.py from case_studies/*/results/metrics.json. Do not edit.\n"
                                        "\\providecommand{\\Res}[2]{\\csname res@#1@#2\\endcsname}\n" + "\n".join(macros) + "\n")
for d in sorted(CS.glob("u*/figures")) + [TF / "figures"]:
    for pdf in d.glob("*.pdf"):
        shutil.copy(pdf, HERE / "Figures" / pdf.name)
print(len(macros), "macros;", len(list(GEN.glob("tab_*.tex"))), "tables")
