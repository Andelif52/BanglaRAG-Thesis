#!/usr/bin/env python3
"""Experiment 6: BM25 on the frozen multiple-gold Bangla Wikipedia benchmark.
Reuses Experiment-1 BM25Okapi index. No neural models or index rebuilding.
Run from Experiment-6 with the same Python environment as previous experiments.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import pickle
import platform
import sqlite3
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KS = (1, 3, 5, 10, 20, 50, 100, 200)
DEPTH = 200
EXPECTED_QA = 2004
EXPECTED_CORPUS = 481510
EXPECTED_QA_HASH = '45129c33e316485eb5c4e21aad93acc74e0009af6780c32bab9e1bc56dfbb9b2'
EXPECTED_CORPUS_HASH = '6cffb9f20d82b487e53b14ac28f5bfe0ca342d137bcd02f0331af09efbc7c74a'
TYPES = ('alternative_evidence', 'complementary_evidence')
METRICS = ('hit', 'recall', 'precision', 'mrr', 'ndcg', 'evidence_coverage', 'complete_evidence')
METHOD = 'BM25'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def write_csv(path, frame):
    tmp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(path)


def load_qa(path):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == EXPECTED_QA_HASH, 'QA file differs from the reviewed validation report. Verify the final dataset before running.')
    data = json.loads(raw.decode('utf-8-sig'))
    require(isinstance(data, list) and len(data) == EXPECTED_QA, 'Unexpected QA count.')
    require(Counter(q['question_type'] for q in data) == Counter(dict(alternative_evidence=1020, complementary_evidence=984)), 'Unexpected evidence type counts.')
    require(len({q['qa_id'] for q in data}) == len(data), 'Duplicate QA IDs.')
    for q in data:
        gold = q['gold_chunk_ids']
        groups = [g['chunk_ids'] for g in q['evidence_groups']]
        require(q['question'].strip() and q['answer'].strip() and gold and all(groups), f'Invalid QA: {q["qa_id"]}')
        require(len(gold) == len(set(gold)) and set(gold) == set().union(*map(set, groups)), f'Gold/group mismatch: {q["qa_id"]}')
        require((q['question_type'] == TYPES[0] and len(groups) == 1 and len(gold) >= 2) or (q['question_type'] == TYPES[1] and len(groups) >= 2), f'Invalid evidence type: {q["qa_id"]}')
    return data, digest


def verify_index_and_corpus(index, corpus_path, log):
    """Verify every index row against its original whitespace-tokenized passage.
    Stream corpus; retain IDs, lengths and document IDs, not full passage text.
    """
    require(type(index).__name__ == 'BM25Okapi', 'Expected the original BM25Okapi index.')
    require(index.corpus_size == EXPECTED_CORPUS, 'Wrong index size.')
    require(len(index.doc_freqs) == len(index.doc_len) == EXPECTED_CORPUS, 'Invalid BM25 index arrays.')
    require((index.k1, index.b, index.epsilon) == (1.5, 0.75, 0.25), 'BM25 hyperparameters differ from original defaults.')
    ids, lengths, docs = [], [], set()
    h = hashlib.sha256()
    with corpus_path.open('rb') as f:
        for raw in f:
            h.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw.decode('utf-8'))
            i = len(ids)
            require(i < index.corpus_size, 'Corpus contains more rows than the index.')
            tokens = row['text'].split()
            require(index.doc_len[i] == len(tokens) and index.doc_freqs[i] == Counter(tokens), f'BM25/corpus row mismatch at row {i}: {row["chunk_id"]}')
            ids.append(row['chunk_id'])
            lengths.append(len(tokens))
            docs.add(row['doc_id'])
            if len(ids) % 100000 == 0:
                log(f'Validated {len(ids):,} index/corpus rows')
    require(len(ids) == EXPECTED_CORPUS and len(set(ids)) == len(ids), 'Wrong corpus count or duplicate chunk IDs.')
    require(h.hexdigest() == EXPECTED_CORPUS_HASH, 'Corpus differs from the validated corpus.')
    require(math.isclose(index.avgdl, sum(lengths)/len(lengths), rel_tol=1e-12), 'Index average document length mismatch.')
    require(all(math.isfinite(x) for x in index.idf.values()), 'Invalid BM25 IDF values.')
    return ids, lengths, len(docs), h.hexdigest()


def evaluate_ranking(retrieved_ids, qa, ks=KS):
    """Binary relevance, macro-average per query downstream; group overlap allowed.
    Any hit satisfies an OR group, all groups must be satisfied for complete evidence.
    """
    require(len(retrieved_ids) >= max(ks), 'Insufficient ranked candidates.')
    require(len(set(retrieved_ids)) == len(retrieved_ids), 'Duplicate ranked candidates.')
    gold = set(qa['gold_chunk_ids'])
    groups = [set(g['chunk_ids']) for g in qa['evidence_groups']]
    require(bool(gold) and bool(groups) and all(groups), 'Empty gold/evidence groups.')
    result = {}
    for k in ks:
        top = retrieved_ids[:k]
        top_set = set(top)
        ranks = [i for i, cid in enumerate(top, 1) if cid in gold]
        hits = len(ranks)
        dcg = sum(1/math.log2(i+1) for i in ranks)
        ideal = sum(1/math.log2(i+1) for i in range(1, min(k, len(gold))+1))
        covered = sum(bool(g & top_set) for g in groups)
        result.update({f'hit@{k}': int(hits > 0), f'recall@{k}': hits/len(gold),
                       f'precision@{k}': hits/k, f'mrr@{k}': 1/ranks[0] if ranks else 0.0,
                       f'ndcg@{k}': dcg/ideal, f'evidence_coverage@{k}': covered/len(groups),
                       f'complete_evidence@{k}': int(covered == len(groups))})
    return result


def retrieve(index, question, chunk_ids):
    start = time.perf_counter()
    scores = index.get_scores(question.split())
    require(scores.shape == (len(chunk_ids),) and np.isfinite(scores).all(), 'Invalid BM25 scores.')
    # Original Experiment-1 full argsort, descending; no alternative tokenizer.
    indices = np.argsort(scores)[-DEPTH:][::-1]
    ranked = [chunk_ids[int(i)] for i in indices]
    ranked_scores = [float(scores[int(i)]) for i in indices]
    return ranked, ranked_scores, (time.perf_counter()-start)*1000


def validate_cached(row, idx, qa, valid_ids):
    require(row['qa_index'] == idx and row['qa_id'] == qa['qa_id'] and row['question'] == qa['question'] and row['answer'] == qa['answer'] and row['gold_chunk_ids'] == qa['gold_chunk_ids'] and row['evidence_groups'] == qa['evidence_groups'] and row['question_type'] == qa['question_type'], f'Checkpoint QA mismatch at {idx}')
    ids, scores = row['top_chunk_ids'], row['top_scores']
    require(len(ids) == len(scores) == DEPTH and len(set(ids)) == DEPTH and set(ids) <= valid_ids, f'Invalid cached ranking at {idx}')
    require(all(math.isfinite(x) for x in scores) and all(a >= b for a,b in zip(scores,scores[1:])), f'Invalid cached scores at {idx}')
    require(math.isfinite(row['bm25_candidate_latency_ms']) and row['bm25_candidate_latency_ms'] >= 0, f'Invalid cached latency at {idx}')


def export(rows, lengths, n_docs, out, log):
    results = out / 'results'
    cache = out / 'cache'
    figures = out / 'figures'
    # Shared candidate cache for Experiments 7-10. First 50/100 are nested prefixes.
    target = cache / 'bm25_top200_candidates_multi_gold.jsonl'
    tmp = target.with_suffix('.jsonl.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(dumps(row)+'\n')
    tmp.replace(target)
    detailed = []
    for row in rows:
        ranked = row['top_chunk_ids']
        gold = set(row['gold_chunk_ids'])
        ranks = {cid: i for i,cid in enumerate(ranked,1) if cid in gold}
        d = dict(method=METHOD, qa_index=row['qa_index'], query_index=row['qa_index'],
                 qa_id=row['qa_id'], question=row['question'], answer=row['answer'],
                 question_type=row['question_type'], gold_chunk_ids=dumps(row['gold_chunk_ids']),
                 evidence_groups=dumps(row['evidence_groups']), num_gold_chunks=len(gold),
                 num_evidence_groups=len(row['evidence_groups']), gold_found_rank=min(ranks.values(), default=-1),
                 gold_chunk_ranks=dumps({cid:ranks.get(cid,-1) for cid in row['gold_chunk_ids']}),
                 retrieved_chunk_ids=dumps(ranked), retrieved_scores=dumps(row['top_scores']),
                 latency_ms=row['bm25_candidate_latency_ms'])
        d.update(evaluate_ranking(ranked,row))
        detailed.append(d)
    df = pd.DataFrame(detailed)
    write_csv(results/'detailed_query_results_experiment_6.csv',df)
    summaries = []
    metric_cols = [f'{m}@{k}' for k in KS for m in METRICS]
    for label in ('all', *TYPES):
        part = df if label == 'all' else df[df.question_type == label]
        require(len(part)>0, f'Empty evaluation subset: {label}')
        s = dict(method=METHOD, question_type=label, num_queries=len(part), candidate_top_n=DEPTH,
                 avg_latency_ms=float(part.latency_ms.mean()), median_latency_ms=float(part.latency_ms.median()),
                 min_latency_ms=float(part.latency_ms.min()), max_latency_ms=float(part.latency_ms.max()),
                 p95_latency_ms=float(part.latency_ms.quantile(.95)), index_reused=True,
                 index_build_time_sec=0.0, embedding_time_sec=0.0,
                 timing_scope='BM25 query scoring + full sorting + top200 ID/score extraction + score checks; excludes index load/validation/checkpoint/export')
        s.update({c:float(part[c].mean()) for c in metric_cols})
        summaries.append(s)
    summary = pd.DataFrame(summaries)
    write_csv(results/'retrieval_summary_experiment_6.csv', summary)
    counts = Counter(cid for row in rows for cid in row['gold_chunk_ids'])
    stats = dict(total_chunks=len(lengths), unique_docs=n_docs, total_qa_pairs=len(rows),
                 alternative_evidence=int((df.question_type==TYPES[0]).sum()),
                 complementary_evidence=int((df.question_type==TYPES[1]).sum()),
                 unique_qa_chunks=len(counts), gold_chunk_assignments=sum(counts.values()),
                 evidence_groups=int(df.num_evidence_groups.sum()), avg_chunk_words=float(np.mean(lengths)),
                 median_chunk_words=float(np.median(lengths)), min_chunk_words=min(lengths), max_chunk_words=max(lengths),
                 avg_qa_per_relevant_chunk=float(np.mean(list(counts.values()))), max_qa_per_relevant_chunk=max(counts.values()))
    write_csv(results/'dataset_statistics_experiment_6.csv',pd.DataFrame([stats]))
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(10,5.5))
        for s in summaries:
            ax.plot(range(len(KS)),[s[f'{metric}@{k}'] for k in KS], marker='o',label=s['question_type'].replace('_',' ').title())
        ax.set(xticks=range(len(KS)),xticklabels=KS,ylim=(0,1.03),xlabel='Retrieval cutoff K',ylabel=metric.replace('_',' ').title(),title=f'Experiment 6 — BM25 {metric.replace("_"," ").title()}@K')
        ax.grid(axis='y',alpha=.25); ax.legend(); fig.tight_layout()
        fig.savefig(figures/f'{metric}_at_k.png',dpi=300); plt.close(fig)
    for data, xlabel, name in [(lengths,'Words per corpus chunk','chunk_length_distribution'),(list(counts.values()),'QA assignments per gold chunk','qa_per_gold_chunk_distribution')]:
        fig, ax=plt.subplots(figsize=(9,5)); ax.hist(data,bins=30); ax.set(xlabel=xlabel,ylabel='Number of chunks',title=xlabel+' distribution'); fig.tight_layout(); fig.savefig(figures/f'{name}.png',dpi=300); plt.close(fig)
    log('All result CSVs, candidate cache and figures saved.')
    print(summary[['question_type','num_queries','hit@10','recall@10','mrr@10','ndcg@10','evidence_coverage@10','complete_evidence@10','hit@200']].to_string(index=False))
    return target


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--index',type=Path,help='Trusted original Experiment-1 BM25 pickle; defaults to root/Experiment-1/outputs/indexes/bm25.pkl')
    ap.add_argument('--output-dir',type=Path,default=HERE/'outputs')
    args=ap.parse_args()
    out=args.output_dir.resolve()
    for sub in ('logs','results','figures','cache'):
        (out/sub).mkdir(parents=True,exist_ok=True)
    def log(message):
        line=f'[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}'
        print(line,flush=True)
        with (out/'logs'/'experiment_6_log.txt').open('a',encoding='utf-8') as f: f.write(line+'\n')
    start=time.perf_counter()
    try:
        log('EXPERIMENT 6 START — multiple-gold BM25')
        qa_path=args.root/'qa_pairs_multi_gold.json'; corpus_path=args.root/'bnwiki_chunks.jsonl'
        index_path=args.index or args.root/'Experiment-1'/'outputs'/'indexes'/'bm25.pkl'
        qa, qa_hash=load_qa(qa_path)
        log(f'Frozen dataset verified: {len(qa):,} queries. Two reviewed overlapping-group warnings accepted.')
        log(f'Loading trusted local BM25 index: {index_path}')
        index_hash=sha256(index_path)
        load_start=time.perf_counter()
        with index_path.open('rb') as f: index=pickle.load(f)
        load_sec=time.perf_counter()-load_start
        log(f'Index loaded in {load_sec:.2f}s. Validating full corpus token frequencies and row order.')
        chunk_ids,lengths,n_docs,corpus_hash=verify_index_and_corpus(index,corpus_path,log)
        valid_ids=set(chunk_ids)
        require(set().union(*(set(q['gold_chunk_ids']) for q in qa)) <= valid_ids,'Missing gold IDs.')
        manifest=dict(experiment=6,method=METHOD,dataset_sha256=qa_hash,corpus_sha256=corpus_hash,index_sha256=index_hash,
                      script_sha256=sha256(Path(__file__)),qa_count=len(qa),corpus_count=len(chunk_ids),
                      index_class=type(index).__name__,k1=index.k1,b=index.b,epsilon=index.epsilon,
                      tokenizer='str.split()',ranking='np.argsort(scores)[-200:][::-1]; original full sort; default NumPy tie ordering',
                      ks=list(KS),candidate_top_n=DEPTH,metrics=list(METRICS),python=platform.python_version(),
                      numpy=np.__version__,rank_bm25=importlib.metadata.version('rank-bm25'),
                      approved_warnings=['MG_C_005','MG_C_013'],index_path=str(index_path.resolve()))
        db=sqlite3.connect(out/'checkpoint.sqlite3',timeout=30)
        try:
            db.execute('PRAGMA synchronous=FULL')
            db.execute('CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY CHECK(id=1), data TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS queries (idx INTEGER PRIMARY KEY, data TEXT NOT NULL)')
            old=db.execute('SELECT data FROM manifest WHERE id=1').fetchone()
            if old is None:
                require(db.execute('SELECT COUNT(*) FROM queries').fetchone()[0]==0,'Checkpoint missing manifest.')
                with db: db.execute('INSERT INTO manifest VALUES(1,?)',(dumps(manifest),))
            else:
                require(json.loads(old[0])==manifest,'Checkpoint manifest mismatch. Use a separate --output-dir for a new run.')
            write_json(out/'run_manifest.json',manifest)
            done={}
            for idx,payload in db.execute('SELECT idx,data FROM queries ORDER BY idx'):
                require(0<=idx<len(qa),'Invalid checkpoint query index.')
                row=json.loads(payload); validate_cached(row,idx,qa[idx],valid_ids); done[idx]=row
            log(f'Checkpoint verified: {len(done):,}/{len(qa):,} completed queries.')
            for i,q in enumerate(qa):
                if i in done: continue
                ids,scores,ms=retrieve(index,q['question'],chunk_ids)
                row=dict(qa_index=i,qa_id=q['qa_id'],question=q['question'],answer=q['answer'],question_type=q['question_type'],
                         gold_chunk_ids=q['gold_chunk_ids'],evidence_groups=q['evidence_groups'],
                         top_chunk_ids=ids,top_scores=scores,bm25_candidate_latency_ms=ms)
                validate_cached(row,i,q,valid_ids)
                with db: db.execute('INSERT INTO queries VALUES(?,?)',(i,dumps(row)))
                done[i]=row
                if len(done)==1 or len(done)%25==0 or len(done)==len(qa):
                    log(f'Completed {len(done):,}/{len(qa):,} | latest BM25 latency {ms:.1f} ms | checkpoint saved')
            rows=[done[i] for i in range(len(qa))]
            cache_path=export(rows,lengths,n_docs,out,log)
            write_json(out/'run_completion.json',dict(status='COMPLETE',num_queries=len(rows),candidate_cache_sha256=sha256(cache_path),
                       total_retrieval_time_sec=sum(r['bm25_candidate_latency_ms'] for r in rows)/1000,
                       index_load_sec_this_run=load_sec,wall_time_sec_this_run=time.perf_counter()-start))
            log('EXPERIMENT 6 COMPLETE')
        finally: db.close()
    except Exception as e:
        log(f'ERROR: {type(e).__name__}: {e}')
        raise

if __name__=='__main__':
    main()
