#!/usr/bin/env python3
"""Experiment 9: BM25 candidate-depth analysis and Top-100 BGE reranking.
Reuses Experiment-6 rankings and preserves physical Experiment-4B CrossEncoder inference.
Python 3.11/CUDA. Run with the existing thesis virtual environment.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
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
TOP_N = 100
BATCH = 16
MAX_LENGTH = 512
EXPECTED_QA = 2004
EXPECTED_CORPUS = 481510
EXPECTED_QA_HASH = '45129c33e316485eb5c4e21aad93acc74e0009af6780c32bab9e1bc56dfbb9b2'
EXPECTED_CORPUS_HASH = '6cffb9f20d82b487e53b14ac28f5bfe0ca342d137bcd02f0331af09efbc7c74a'
EXPECTED_CACHE_HASH = '9ec8638b2029dee0266cd0c3f7784d32f9f83e845650b449f400129e38c0b385'
TYPES = ('alternative_evidence', 'complementary_evidence')
METRICS = ('hit', 'recall', 'precision', 'mrr', 'ndcg', 'evidence_coverage', 'complete_evidence')
BASE200 = 'BM25_Top200_candidate_order'
BASE100 = 'BM25_Top100_candidate_order'
METHOD = 'BM25_Top100_plus_BGE_M3'
MODEL = 'BAAI/bge-reranker-v2-m3'
REVISION = '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'
SET_METRICS = ('hit','recall','precision','evidence_coverage','complete_evidence')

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


def validate_cached(row, idx, qa, valid_ids):
    require(row['qa_index'] == idx and row['qa_id'] == qa['qa_id'] and row['question'] == qa['question'] and row['answer'] == qa['answer'] and row['gold_chunk_ids'] == qa['gold_chunk_ids'] and row['evidence_groups'] == qa['evidence_groups'] and row['question_type'] == qa['question_type'], f'Checkpoint QA mismatch at {idx}')
    ids, scores = row['top_chunk_ids'], row['top_scores']
    require(len(ids) == len(scores) == DEPTH and len(set(ids)) == DEPTH and set(ids) <= valid_ids, f'Invalid cached ranking at {idx}')
    require(all(math.isfinite(x) for x in scores) and all(a >= b for a,b in zip(scores,scores[1:])), f'Invalid cached scores at {idx}')
    require(math.isfinite(row['bm25_candidate_latency_ms']) and row['bm25_candidate_latency_ms'] >= 0, f'Invalid cached latency at {idx}')


def read_cache(path, qa):
    require(sha256(path) == EXPECTED_CACHE_HASH, 'Experiment-6 cache hash differs from the verified cache.')
    with path.open(encoding='utf-8-sig') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    require(len(rows) == len(qa), 'Cache QA count mismatch.')
    return rows


def stream_corpus(path, wanted, log):
    """Keep only top-100 candidate texts; verify all IDs and full corpus hash."""
    h = hashlib.sha256()
    valid_ids, passages = set(), {}
    count = 0
    with path.open('rb') as f:
        for raw in f:
            h.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw.decode('utf-8'))
            cid = row['chunk_id']
            require(cid not in valid_ids, f'Duplicate corpus ID: {cid}')
            valid_ids.add(cid)
            count += 1
            if cid in wanted:
                text = row['text']
                require(isinstance(text, str) and bool(text.strip()), f'Empty candidate text: {cid}')
                passages[cid] = text
            if count % 100000 == 0:
                log(f'Checked {count:,} corpus rows')
    require(count == EXPECTED_CORPUS and h.hexdigest() == EXPECTED_CORPUS_HASH,
            'Corpus count/hash differs from Experiment 6.')
    require(wanted == set(passages), 'Missing top-100 candidate passages.')
    return valid_ids, passages


def baseline_record(row):
    return dict(ranked_ids=row['top_chunk_ids'][:TOP_N], ranked_scores=row['top_scores'][:TOP_N], rerank_latency_ms=0.0)


def validate_result(record, candidate):
    ids, scores = record['ranked_ids'], record['ranked_scores']
    require(len(ids) == len(scores) == TOP_N and len(set(ids)) == TOP_N,
            'Invalid reranked candidate count or duplicate ID.')
    require(set(ids) == set(candidate['top_chunk_ids'][:TOP_N]), 'Reranking changed candidate membership.')
    require(all(math.isfinite(s) for s in scores) and all(a >= b for a,b in zip(scores,scores[1:])), 'Invalid or unsorted scores.')
    require(math.isfinite(record['rerank_latency_ms']) and record['rerank_latency_ms'] >= 0, 'Invalid rerank latency.')
    # At the full candidate depth, all set-based metrics must remain unchanged.
    before = evaluate_ranking(candidate['top_chunk_ids'][:TOP_N], candidate, (TOP_N,))
    after = evaluate_ranking(ids, candidate, (TOP_N,))
    for m in ('hit','recall','precision','evidence_coverage','complete_evidence'):
        require(before[f'{m}@{TOP_N}'] == after[f'{m}@{TOP_N}'], f'Candidate invariant failed: {m}')


def compare_baseline(baseline, exp6_summary):
    require(set(exp6_summary.question_type)=={'all',*TYPES} and len(exp6_summary)==3, 'Unexpected Experiment-6 summary.')
    for _,row in baseline.iterrows():
        old=exp6_summary[exp6_summary.question_type==row.question_type].iloc[0]
        require(int(old.num_queries)==int(row.num_queries), 'Baseline query count mismatch.')
        for k in KS:
            for m in METRICS:
                key=f'{m}@{k}'
                require(math.isclose(float(row[key]),float(old[key]),abs_tol=1e-12,rel_tol=1e-12), f'Experiment-6 baseline mismatch: {row.question_type} {key}')


def open_checkpoint(path, manifest):
    db=sqlite3.connect(path,timeout=30)
    try:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY CHECK(id=1), data TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS queries (method TEXT NOT NULL, idx INTEGER NOT NULL, data TEXT NOT NULL, PRIMARY KEY(method,idx))')
        old=db.execute('SELECT data FROM manifest WHERE id=1').fetchone()
        if old is None:
            require(db.execute('SELECT COUNT(*) FROM queries').fetchone()[0]==0,'Checkpoint missing manifest.')
            with db: db.execute('INSERT INTO manifest VALUES (1,?)',(dumps(manifest),))
        else:
            require(json.loads(old[0])==manifest,'Checkpoint manifest mismatch; use a separate --output-dir for a changed configuration.')
        return db
    except Exception:
        db.close(); raise


def read_completed(db,method,candidates):
    done={}
    for i,payload in db.execute('SELECT idx,data FROM queries WHERE method=? ORDER BY idx',(method,)):
        require(0<=i<len(candidates),'Invalid checkpoint query index.')
        r=json.loads(payload)
        require(r['qa_id']==candidates[i]['qa_id'],'Checkpoint QA mismatch.')
        validate_result(r,candidates[i]);done[i]=r
    return done


def detail_frame(method, candidates, depth, records=None):
    ks = tuple(k for k in KS if k <= depth)
    require(records is None or len(records)==len(candidates), 'Incomplete reranking results.')
    rows=[]
    for i,c in enumerate(candidates):
        original=c['top_chunk_ids'][:depth]
        if records is None:
            ids=original; scores=c['top_scores'][:depth]; ms=0.0
        else:
            r=records[i]; validate_result(r,c)
            require(r['qa_id']==c['qa_id'], 'Reranked QA mismatch.')
            ids=r['ranked_ids']; scores=r['ranked_scores']; ms=r['rerank_latency_ms']
        ranks={cid:j for j,cid in enumerate(ids,1)}
        gold_ranks={cid:ranks.get(cid,-1) for cid in c['gold_chunk_ids']}
        d=dict(method=method,qa_index=i,query_index=i,qa_id=c['qa_id'],question=c['question'],answer=c['answer'],
               question_type=c['question_type'],gold_chunk_ids=dumps(c['gold_chunk_ids']),evidence_groups=dumps(c['evidence_groups']),
               num_gold_chunks=len(c['gold_chunk_ids']),num_evidence_groups=len(c['evidence_groups']),
               gold_found_rank=min((v for v in gold_ranks.values() if v>0),default=-1),gold_chunk_ranks=dumps(gold_ranks),
               candidate_top_n=depth,original_bm25_chunk_ids=dumps(original),original_bm25_scores=dumps(c['top_scores'][:depth]),
               retrieved_chunk_ids=dumps(ids),retrieved_scores=dumps(scores),
               score_type='bm25' if records is None else 'cross_encoder_predict_default_activation',
               bm25_candidate_latency_ms=c['bm25_candidate_latency_ms'],rerank_latency_ms=ms,
               estimated_combined_latency_ms=c['bm25_candidate_latency_ms']+ms)
        d.update(evaluate_ranking(ids,c,ks));rows.append(d)
    return pd.DataFrame(rows)


def summarize(df):
    depth=int(df.candidate_top_n.iloc[0]); method=df.method.iloc[0]; rows=[]
    for label in ('all',*TYPES):
        part=df if label=='all' else df[df.question_type==label]
        require(len(part)>0,'Empty subset: '+label)
        latency=part.rerank_latency_ms
        d=dict(method=method,question_type=label,num_queries=len(part),candidate_top_n=depth,
               reranker_model_name=MODEL if method==METHOD else 'none',
               avg_bm25_candidate_latency_ms=float(part.bm25_candidate_latency_ms.mean()),
               avg_rerank_latency_ms=float(latency.mean()),median_rerank_latency_ms=float(latency.median()),
               p95_rerank_latency_ms=float(latency.quantile(.95)),max_rerank_latency_ms=float(latency.max()),
               rerank_time_sec=float(latency.sum()/1000),avg_estimated_combined_latency_ms=float(part.estimated_combined_latency_ms.mean()),
               timing_scope='Historical Exp6 Top-200 BM25; synchronized CrossEncoder.predict only for reranking; combined is an estimate')
        d.update({f'{m}@{k}':float(part[f'{m}@{k}'].mean()) for k in KS if k<=depth for m in METRICS})
        rows.append(d)
    return pd.DataFrame(rows)


def depth_table(summary):
    return pd.DataFrame([dict(question_type=s.question_type,num_queries=int(s.num_queries),candidate_top_n=k,
                              **{m:float(s[f'{m}@{k}']) for m in METRICS})
                         for _,s in summary.iterrows() for k in (50,100,200)])


def export_paired(base, reranked, out):
    require(base.qa_id.tolist()==reranked.qa_id.tolist(),'Paired QA mismatch.')
    results=[]
    for label in ('all',*TYPES):
        mask=np.ones(len(base),dtype=bool) if label=='all' else base.question_type.to_numpy()==label
        for k in KS:
            if k>TOP_N:continue
            for m in METRICS:
                delta=reranked.loc[mask,f'{m}@{k}'].to_numpy()-base.loc[mask,f'{m}@{k}'].to_numpy()
                results.append(dict(method=METHOD,baseline=BASE100,question_type=label,k=k,metric=m,num_queries=len(delta),
                                    mean_delta=float(delta.mean()),improved=int((delta>1e-12).sum()),
                                    worsened=int((delta< -1e-12).sum()),unchanged=int((np.abs(delta)<=1e-12).sum())))
    write_csv(out/'results'/'paired_comparison_experiment_9.csv',pd.DataFrame(results))


def graphs(summary, out, baseline_only=False):
    # Never plot unavailable @200 reranker metrics as zero.
    for label in ('all',*TYPES):
        part=summary[summary.question_type==label]
        for m in METRICS:
            if baseline_only:
                methods=[BASE200]; ks=KS; name='depth'
            else:
                methods=[BASE100,METHOD]; ks=tuple(k for k in KS if k<=TOP_N); name='reranking'
            fig,ax=plt.subplots(figsize=(9,5))
            for method in methods:
                s=part[part.method==method].iloc[0]
                ax.plot(range(len(ks)),[s[f'{m}@{k}'] for k in ks],marker='o',label={BASE200:'BM25 Top-200',BASE100:'BM25 Top-100',METHOD:'BM25 Top-100 + BGE'}[method])
            ax.set(xticks=range(len(ks)),xticklabels=ks,ylim=(0,1.03),xlabel='Cutoff K',ylabel=m.replace('_',' ').title(),title=f'Experiment 9 — {label.replace("_"," ").title()}: {m.replace("_"," ").title()}@K')
            ax.grid(axis='y',alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/'figures'/f'{name}_{label}_{m}_at_k.png',dpi=300);plt.close(fig)


def predict(model,pairs):
    # Original physical Exp4B inference: default CrossEncoder activation, joint pair, 512 tokens.
    scores=np.asarray(model.predict(pairs,batch_size=BATCH,show_progress_bar=False)).reshape(-1)
    require(scores.shape==(len(pairs),) and np.isfinite(scores).all(),'Unexpected CrossEncoder scores.')
    return scores


def run_method(db,candidates,passages,model,torch,log):
    done=read_completed(db,METHOD,candidates)
    log(f'{len(done):,}/{len(candidates):,} questions already checkpointed.')
    if len(done)==len(candidates):return done
    c=candidates[next(i for i in range(len(candidates)) if i not in done)]
    predict(model,[[c['question'],passages[cid]] for cid in c['top_chunk_ids'][:TOP_N]])
    torch.cuda.synchronize();log('Warmup and finite score checks passed; excluded from timing.')
    for i,c in enumerate(candidates):
        if i in done:continue
        ids=c['top_chunk_ids'][:TOP_N]
        pairs=[[c['question'],passages[cid]] for cid in ids]
        torch.cuda.synchronize();start=time.perf_counter()
        scores=predict(model,pairs);torch.cuda.synchronize()
        ms=(time.perf_counter()-start)*1000
        order=np.argsort(scores)[::-1]
        r=dict(qa_id=c['qa_id'],ranked_ids=[ids[int(j)] for j in order],ranked_scores=[float(scores[int(j)]) for j in order],rerank_latency_ms=ms)
        validate_result(r,c)
        with db:db.execute('INSERT INTO queries VALUES (?,?,?)',(METHOD,i,dumps(r)))
        done[i]=r
        if len(done)==1 or len(done)%25==0 or len(done)==len(candidates):log(f'{len(done):,}/{len(candidates):,} | {ms:.1f} ms | checkpoint saved')
    return done


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--output-dir',type=Path,default=HERE/'outputs')
    ap.add_argument('--phase',choices=['both','candidates'],default='both',help='Run both stages (default), or candidate-depth analysis only.')
    args=ap.parse_args();root=args.root.resolve();out=args.output_dir.resolve()
    for sub in ('logs','results','figures'):(out/sub).mkdir(parents=True,exist_ok=True)
    def log(msg):
        line=f'[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}';print(line,flush=True)
        with (out/'logs'/'experiment_9_log.txt').open('a',encoding='utf-8') as f:f.write(line+'\n')
    start=time.perf_counter()
    try:
        log('EXPERIMENT 9 START — candidate depth + Top-100 BGE reranking')
        exp6=root/'Experiment-6'/'outputs'
        m6=json.loads((exp6/'run_manifest.json').read_text(encoding='utf-8-sig'))
        c6=json.loads((exp6/'run_completion.json').read_text(encoding='utf-8-sig'))
        require(m6['experiment']==6 and m6['dataset_sha256']==EXPECTED_QA_HASH and m6['corpus_sha256']==EXPECTED_CORPUS_HASH and m6['qa_count']==EXPECTED_QA and m6['corpus_count']==EXPECTED_CORPUS and m6['candidate_top_n']==DEPTH,'Experiment-6 manifest mismatch.')
        require(c6['status']=='COMPLETE' and c6['num_queries']==EXPECTED_QA and c6['candidate_cache_sha256']==EXPECTED_CACHE_HASH,'Experiment-6 completion mismatch.')
        qa,qa_hash=load_qa(root/'qa_pairs_multi_gold.json')
        candidates=read_cache(exp6/'cache'/'bm25_top200_candidates_multi_gold.jsonl',qa)
        wanted={cid for c in candidates for cid in c['top_chunk_ids'][:TOP_N]} if args.phase=='both' else set()
        log(f'Dataset and cache hashes verified. Retaining {len(wanted):,} unique passages.')
        valid,passages=stream_corpus(root/'bnwiki_chunks.jsonl',wanted,log)
        for i,c in enumerate(candidates):validate_cached(c,i,qa[i],valid)
        require(set().union(*(set(q['gold_chunk_ids']) for q in qa))<=valid,'Missing gold IDs.')
        del valid
        base200=detail_frame(BASE200,candidates,DEPTH);s200=summarize(base200)
        compare_baseline(s200,pd.read_csv(exp6/'results'/'retrieval_summary_experiment_6.csv',encoding='utf-8-sig'))
        base100=detail_frame(BASE100,candidates,TOP_N);s100=summarize(base100)
        log('All 168 baseline summary metrics match Experiment 6. No BM25 retrieval repeated.')
        for method,frame in ((BASE200,base200),(BASE100,base100)):
            write_csv(out/'results'/f'detailed_query_results_{method}.csv',frame)
        write_csv(out/'results'/'retrieval_summary_experiment_9A.csv',s200)
        write_csv(out/'results'/'candidate_depth_analysis_experiment_9.csv',depth_table(s200))
        graphs(s200,out,baseline_only=True)
        log('Stage 9A complete; candidate-depth tables and graphs saved.')
        print(depth_table(s200).to_string(index=False))
        if args.phase=='candidates':return
        import torch
        from huggingface_hub import snapshot_download
        from sentence_transformers import CrossEncoder
        require(torch.cuda.is_available(),'CUDA unavailable; use thesis CUDA virtual environment.')
        snapshot=Path(snapshot_download(repo_id=MODEL,revision=REVISION,local_files_only=True))
        require(snapshot.name==REVISION,'Unexpected model revision.')
        model=CrossEncoder(str(snapshot),device='cuda',max_length=MAX_LENGTH)
        model.model.float();model.model.eval()
        require(next(model.model.parameters()).dtype==torch.float32,'Unexpected model dtype.')
        activation=getattr(model,'activation_fn',getattr(model,'default_activation_function',None))
        manifest=dict(experiment=9,dataset_sha256=qa_hash,corpus_sha256=EXPECTED_CORPUS_HASH,candidate_cache_sha256=EXPECTED_CACHE_HASH,
                      source_exp6_manifest_sha256=sha256(exp6/'run_manifest.json'),source_exp6_completion_sha256=sha256(exp6/'run_completion.json'),
                      script_sha256=sha256(Path(__file__)),qa_count=len(qa),corpus_count=EXPECTED_CORPUS,depths=[50,100,200],candidate_top_n=TOP_N,
                      model=MODEL,model_revision=REVISION,max_length=MAX_LENGTH,batch_size=BATCH,dtype='float32',device=torch.cuda.get_device_name(0),
                      python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                      transformers=importlib.metadata.version('transformers'),sentence_transformers=importlib.metadata.version('sentence-transformers'),
                      huggingface_hub=importlib.metadata.version('huggingface-hub'),
                      ks=list(KS),metrics=list(METRICS),activation=type(activation).__name__,
                      scoring='Original Exp4B CrossEncoder.predict default activation and descending NumPy argsort; fixed Exp6 BM25 prefix',
                      timing_scope='CUDA-synchronized prediction only; excludes pair assembly, sorting, validation, warmup, model load, checkpoint; historical BM25 Top-200')
        db=open_checkpoint(out/'checkpoint.sqlite3',manifest)
        try:
            require({m for (m,) in db.execute('SELECT DISTINCT method FROM queries')}<={METHOD},'Unknown checkpoint method.')
            write_json(out/'run_manifest.json',manifest)
            log(f'GPU: {manifest["device"]}; model revision: {REVISION}; activation: {manifest["activation"]}')
            write_csv(out/'results'/'retrieval_summary_experiment_9_partial.csv',pd.concat([s200,s100],ignore_index=True))
            records=run_method(db,candidates,passages,model,torch,log)
            reranked=detail_frame(METHOD,candidates,TOP_N,records);sr=summarize(reranked)
            for m in SET_METRICS:
                require(np.array_equal(base100[f'{m}@100'],reranked[f'{m}@100']),f'Full-pool invariant failed: {m}')
            write_csv(out/'results'/f'detailed_query_results_{METHOD}.csv',reranked)
            write_csv(out/'results'/'retrieval_summary_experiment_9B.csv',sr)
            summary=pd.concat([s200,s100,sr],ignore_index=True)
            write_csv(out/'results'/'retrieval_summary_experiment_9.csv',summary)
            write_csv(out/'results'/'retrieval_summary_experiment_9_partial.csv',summary)
            export_paired(base100,reranked,out);graphs(summary,out)
            write_json(out/'run_completion.json',dict(status='COMPLETE',num_queries=len(qa),cross_encoder_pairs=len(qa)*TOP_N,
                       candidate_cache_sha256=EXPECTED_CACHE_HASH,rerank_time_sec=float(reranked.rerank_latency_ms.sum()/1000),
                       summary_sha256=sha256(out/'results'/'retrieval_summary_experiment_9.csv'),
                       detailed_sha256={m:sha256(out/'results'/f'detailed_query_results_{m}.csv') for m in (BASE200,BASE100,METHOD)},
                       wall_time_sec_this_run=time.perf_counter()-start))
            print(summary[summary.question_type=='all'][['method','hit@1','recall@10','mrr@10','ndcg@10','complete_evidence@10','recall@100']].to_string(index=False))
            log('EXPERIMENT 9 COMPLETE — both stages completed.')
        finally:
            db.close();del model;gc.collect();torch.cuda.empty_cache()
    except Exception as exc:
        log(f'ERROR: {type(exc).__name__}: {exc}');raise


if __name__=='__main__':
    main()
