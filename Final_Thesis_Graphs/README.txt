BANGLA RAG THESIS — CONSOLIDATED FIGURES

14 figures; each supplied as 300 dpi PNG and vector SVG. PNG is convenient for Word and slides; SVG is useful for scalable placement and editing. See figure_index.csv and chart_data/ for exact plotted values and source mappings.

SOURCES AND SCOPE
- Single-gold: 1,957 questions; retrieval_summary.csv (BM25) and retrieval_summary_experiment_5.csv (combined RRF and BGE reranking). Raw summary CSVs for the other single-gold experiments were not available among the supplied files. Their values are transcribed from 4940_Report.pdf Tables 4.3–4.6 (printed pp. 34, 37, 39) at the report's four-decimal precision. BM25 Recall@50 and the corrected candidate-depth plot use Table 4.4. For an exact full-precision update, supply original single-gold summary CSVs. Common K=1,5,10,50 used for single-gold comparisons; no values interpolated at unreported K.
- Multiple-gold: 2,004 questions (1,020 alternative; 984 complementary); retrieval_summary_experiment_6.csv through retrieval_summary_experiment_10.csv. Only nine distinct retained methods plotted; duplicate BM25 candidate-order controls not counted as separate methods. Ranking quality uses K=10, and the question-type comparison uses Complete Evidence@10. Single-gold and multiple-gold recall are distinct metrics and kept separate.
- Physical Experiment 3 = original report Experiment 4 (dense and RRF); physical Experiment 4 = original report Experiment 3 (BM25 Top100). Configuration names rather than ambiguous experiment numbers are used. The label RRF + BGE rerank denotes RRF BM25 + BGE-M3 dense, followed by BGE cross-encoder reranking (Exp5/10). BM25-50 + mMARCO refers to the retained cross-encoder reranker. BM25-50 + BGE rerank uses raw logits; BM25-100 + BGE rerank and RRF + BGE rerank use CrossEncoder in their historical configurations.
- Generation: generation_summary.csv and generation_answers.csv. Summary means checked against all 1,100 answer rows. Each of 11 conditions covers the same 100 questions (50 per type). Evidence metrics omit generator-only condition, since supplied evidence is not applicable. Gold evidence is an oracle reference, not a guaranteed performance ceiling. The complete/incomplete comparison pools 900 answers across nine retrieval conditions, excluding both controls; repeated questions mean these are descriptive groups, not independent observations or proof of causality.
- Reranking times are recorded stage-level latencies, not end-to-end times; timing scopes and run conditions differ. Experiment 7 and 9 measure prediction only, while Experiment 10 also includes pair construction and sorting. Generation wall times exclude retrieval. Do not claim a controlled speedup solely from these plots.
- EM/F1 quantify reference answer overlap, not independently verified factual correctness or faithfulness.

CORRECTION
Original generate_exp3_graphs.py searches for recall@K and candidate_top_n, but experiment_4A_bm25_candidate_recall.py outputs candidate_recall@K and max_candidates. The corrected candidate-expansion figure uses the original report's Table 4.4. No original script or experiment result file was modified. The original generated plot and raw single-gold candidate summary were not available for direct numerical verification here.

REPRODUCTION
Requires Python, pandas, NumPy and Matplotlib. Place the input CSVs named in create_final_thesis_graphs.py together in an input directory, then run:
python create_final_thesis_graphs.py --input-dir PATH_TO_CSVS --output-dir PATH_TO_NEW_OUTPUTS
The archived report values are explicitly transcribed in the script. No model inference or index rebuilding is required. The chart_data files preserve the numeric inputs so that figures can also be recreated manually. 
