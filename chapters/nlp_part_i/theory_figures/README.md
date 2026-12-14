# Theory-section figures, Chapter 8 (NLP Part I)

Each script computes its figures from real data or a real trained model, writes it to `figures/`
(PDF, SVG, PNG) and the numbers it plots to `results/<name>.json`. The manuscript generator
(`manuscript/generate_results_tex.py`) copies the PDFs to `manuscript/Figures/` and turns the JSON
values into `\Res{tf}{...}` macros, so the text quotes measured values.

| Script | Figure label | Data or model |
|---|---|---|
| tf_embedding_geometry.py | fig:embedding_geometry | GloVe 6B 100-d (gensim-data `glove-wiki-gigaword-100`) |
| tf_pca_projection.py | fig:embedding_illustration | same GloVe vectors, 5,000 most frequent words |
| tf_sampled_softmax.py | fig:softmax | skip-gram Word2Vec trained on IMDb training reviews |
| tf_knn_domain.py | fig:cosine | GloVe and the IMDb skip-gram model |
| tf_glove_fit.py | fig:glove_pipeline | GloVe trained on CISI with the u02 settings |
| tf_fasttext_oov.py | fig:fasttext_subword | fastText on the u03 PubMed corpus, NCBI test mentions |
| tf_bilstm_directions.py | fig:bilstm | u05 BiLSTM (seed 1729), UCI test sentences |
| tf_ie_worked_example.py | fig:ie_kg_pipeline | BC5CDR PMID 9226773 with u08 mentions and u12 edges |
| tf_gpt4_benchmarks.py | fig:gpt4 | published values, GPT-4 Technical Report Table 2 |
| tf_temperature.py | fig:chatgpt | DistilGPT-2 (`distilbert/distilgpt2`, pinned revision) |
| tf_lee_corpus.py | fig:nlp1_hs_corpus, fig:nlp1_glove_corpus_real, fig:nlp1_fasttext_ngrams_real, fig:target_context, fig:cbow_diagram, fig:skipgram | Lee background corpus shipped with gensim; CBOW and skip-gram trained here |
| tf_structural.py | fig:nlp1_nce_analytical, fig:nlp1_embedding_matrix_scientific, fig:31, fig:18 | exact formulas and masks; IMDb skip-gram vocabulary and vectors |

Run with `NLP1_DATA` pointing at the data root used by `case_studies/data_acquisition/acquire.py`.
The IMDb skip-gram model is trained on first use and cached under `$NLP1_DATA/models/`.
