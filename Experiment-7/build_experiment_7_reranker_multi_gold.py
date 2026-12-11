#!/usr/bin/env python3
"""Experiment 7: BM25 Top-50 + mMARCO and BGE reranking, multiple-gold QA.
Reuses the verified Experiment-6 cache; original Experiment-2 pair scoring.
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
KS = (1, 3, 5, 10, 20, 50)
DEPTH = 200  # validation depth of the source cache
TOP_N = 50
BATCH = 16
MAX_LENGTH = 512
EXPECTED_QA = 2004
EXPECTED_CORPUS = 481510
EXPECTED_QA_HASH = '45129c33e316485eb5c4e21aad93acc74e0009af6780c32bab9e1bc56dfbb9b2'
EXPECTED_CORPUS_HASH = '6cffb9f20d82b487e53b14ac28f5bfe0ca342d137bcd02f0331af09efbc7c74a'
EXPECTED_CACHE_HASH = '9ec8638b2029dee0266cd0c3f7784d32f9f83e845650b449f400129e38c0b385'
TYPES = ('alternative_evidence', 'complementary_evidence')
METRICS = ('hit', 'recall', 'precision', 'mrr', 'ndcg', 'evidence_coverage', 'complete_evidence')
BASE = 'BM25_Top50_candidate_order'
MODELS = {
    'BM25_Top50_plus_mMARCO_MiniLM': 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1',
    'BM25_Top50_plus_BGE_M3': 'BAAI/bge-reranker-v2-m3',
}

# Exact metric formulas and QA/cache checks from Experiment 6.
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
    """Keep only top-50 candidate texts; verify all IDs and full corpus hash."""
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
    require(wanted == set(passages), 'Missing top-50 candidate passages.')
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


def detail_frame(method, records, candidates):
    rows = []
    require(len(records) == len(candidates), 'Cannot export incomplete method.')
    for i, c in enumerate(candidates):
        r = records[i]
        validate_result(r, c)
        ids = r['ranked_ids']
        ranks = {cid:j for j,cid in enumerate(ids,1) if cid in set(c['gold_chunk_ids'])}
        d = dict(method=method, qa_index=i, query_index=i, qa_id=c['qa_id'], question=c['question'],
                 answer=c['answer'], question_type=c['question_type'], gold_chunk_ids=dumps(c['gold_chunk_ids']),
                 evidence_groups=dumps(c['evidence_groups']), num_gold_chunks=len(c['gold_chunk_ids']),
                 num_evidence_groups=len(c['evidence_groups']), gold_found_rank=min(ranks.values(),default=-1),
                 gold_chunk_ranks=dumps({cid:ranks.get(cid,-1) for cid in c['gold_chunk_ids']}),
                 original_bm25_chunk_ids=dumps(c['top_chunk_ids'][:TOP_N]),
                 original_bm25_scores=dumps(c['top_scores'][:TOP_N]),
                 retrieved_chunk_ids=dumps(ids), retrieved_scores=dumps(r['ranked_scores']),
                 score_type='bm25' if method==BASE else 'raw_cross_encoder_logit',
                 bm25_candidate_latency_ms=c['bm25_candidate_latency_ms'],
                 rerank_latency_ms=r['rerank_latency_ms'],
                 estimated_combined_latency_ms=c['bm25_candidate_latency_ms']+r['rerank_latency_ms'])
        d.update(evaluate_ranking(ids,c))
        rows.append(d)
    return pd.DataFrame(rows)


def summarize(df):
    method = str(df.method.iloc[0]); result=[]
    for label in ('all',*TYPES):
        part = df if label=='all' else df[df.question_type==label]
        require(len(part)>0, f'Empty subset {label}')
        s=dict(method=method,question_type=label,num_queries=len(part),candidate_top_n=TOP_N,
               reranker_model_name=MODELS.get(method,'none'), batch_size=BATCH if method!=BASE else 0,
               max_length=MAX_LENGTH if method!=BASE else 0,
               cross_encoder_pairs=TOP_N*len(part) if method!=BASE else 0,
               avg_bm25_candidate_latency_ms=float(part.bm25_candidate_latency_ms.mean()),
               avg_rerank_latency_ms=float(part.rerank_latency_ms.mean()),
               median_rerank_latency_ms=float(part.rerank_latency_ms.median()),
               p95_rerank_latency_ms=float(part.rerank_latency_ms.quantile(.95)),
               rerank_time_sec=float(part.rerank_latency_ms.sum()/1000),
               avg_estimated_combined_latency_ms=float(part.estimated_combined_latency_ms.mean()),
               timing_scope='BM25 historical Top-200 from Exp6; rerank prediction only (tokenization + forward + CPU score transfer); combined is a sum, not measured end-to-end')
        s.update({f'{m}@{k}':float(part[f'{m}@{k}'].mean()) for k in KS for m in METRICS})
        result.append(s)
    return pd.DataFrame(result)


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


class PairReranker:
    """Original Exp2 AutoTokenizer/AutoModel pair inference, no fine-tuning."""
    def __init__(self,snapshot,torch,device):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch=torch; self.device=device
        self.tokenizer=AutoTokenizer.from_pretrained(str(snapshot),trust_remote_code=True,local_files_only=True)
        self.model=AutoModelForSequenceClassification.from_pretrained(str(snapshot),trust_remote_code=True,local_files_only=True,torch_dtype=torch.float32)
        self.model.to(device);self.model.eval()
        require(next(self.model.parameters()).dtype==torch.float32,'Unexpected model dtype.')

    def predict(self,pairs,batch_size=BATCH):
        scores=[];torch=self.torch
        with torch.no_grad():
            for start in range(0,len(pairs),batch_size):
                batch=pairs[start:start+batch_size]
                # Same joint query/passage input, truncation and raw logits as Exp2.
                encoded=self.tokenizer([p[0] for p in batch],[p[1] for p in batch],padding=True,truncation=True,max_length=MAX_LENGTH,return_tensors='pt')
                logits=self.model(**{k:v.to(self.device) for k,v in encoded.items()}).logits
                require(logits.ndim==2 and logits.shape[0]==len(batch),'Unexpected model output shape.')
                values=logits.squeeze(-1) if logits.shape[-1]==1 else logits[:,-1]
                scores.extend(values.detach().cpu().float().numpy().tolist())
        result=np.asarray(scores,dtype=np.float32)
        require(result.shape==(len(pairs),) and np.isfinite(result).all(),'Invalid cross-encoder scores.')
        return result


def run_method(db, method, candidates, passages, snapshot, torch, log):
    done=read_completed(db,method,candidates)
    log(f'{method}: {len(done):,}/{len(candidates):,} queries already checkpointed.')
    if len(done)==len(candidates):
        return done
    reranker=PairReranker(snapshot,torch,'cuda')
    try:
        first=next(i for i in range(len(candidates)) if i not in done)
        c=candidates[first]
        warm=[[c['question'],passages[cid]] for cid in c['top_chunk_ids'][:TOP_N]]
        reranker.predict(warm);torch.cuda.synchronize()
        log('CUDA warmup and finite score checks passed (excluded from timing).')
        for i,c in enumerate(candidates):
            if i in done:continue
            ids=c['top_chunk_ids'][:TOP_N]
            pairs=[[c['question'],passages[cid]] for cid in ids]
            torch.cuda.synchronize(); start=time.perf_counter()
            scores=reranker.predict(pairs);torch.cuda.synchronize()
            ms=(time.perf_counter()-start)*1000
            order=np.argsort(scores)[::-1]  # original Exp2 ordering
            r=dict(qa_id=c['qa_id'],ranked_ids=[ids[int(j)] for j in order],
                   ranked_scores=[float(scores[int(j)]) for j in order],rerank_latency_ms=ms)
            validate_result(r,c)
            with db:db.execute('INSERT INTO queries VALUES (?,?,?)',(method,i,dumps(r)))
            done[i]=r
            if len(done)==1 or len(done)%25==0 or len(done)==len(candidates):
                log(f'{method}: {len(done):,}/{len(candidates):,} | {ms:.1f} ms | checkpoint saved')
        return done
    finally:
        del reranker;gc.collect();torch.cuda.empty_cache()


def export_paired(frames,out):
    base=frames[BASE];results=[]
    for method,df in frames.items():
        if method==BASE:continue
        require(df.qa_id.tolist()==base.qa_id.tolist(),'Paired QA alignment mismatch.')
        for label in ('all',*TYPES):
            mask=np.ones(len(base),dtype=bool) if label=='all' else base.question_type.to_numpy()==label
            for k in KS:
                for m in METRICS:
                    delta=df.loc[mask,f'{m}@{k}'].to_numpy()-base.loc[mask,f'{m}@{k}'].to_numpy()
                    results.append(dict(method=method,question_type=label,k=k,metric=m,num_queries=len(delta),mean_delta=float(delta.mean()),improved=int((delta>1e-12).sum()),worsened=int((delta< -1e-12).sum()),unchanged=int((np.abs(delta)<=1e-12).sum())))
    write_csv(out/'results'/'paired_comparison_experiment_7.csv',pd.DataFrame(results))


def graphs(summary,out):
    names={BASE:'BM25',list(MODELS)[0]:'BM25 + mMARCO',list(MODELS)[1]:'BM25 + BGE'}
    for label in ('all',*TYPES):
        part=summary[summary.question_type==label]
        for m in METRICS:
            fig,ax=plt.subplots(figsize=(9,5))
            for _,s in part.iterrows():
                ax.plot(range(len(KS)),[s[f'{m}@{k}'] for k in KS],marker='o',label=names[s.method])
            ax.set(xticks=range(len(KS)),xticklabels=KS,ylim=(0,1.03),xlabel='Cutoff K',ylabel=m.replace('_',' ').title(),title=f'Experiment 7 — {label.replace("_"," ").title()}: {m.replace("_"," ").title()}@K')
            ax.grid(axis='y',alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/'figures'/f'{label}_{m}_at_k.png',dpi=300);plt.close(fig)
    part=summary[(summary.question_type=='all') & (summary.method!=BASE)]
    fig,ax=plt.subplots(figsize=(8,5));ax.bar([names[x] for x in part.method],part.avg_rerank_latency_ms)
    ax.set(ylabel='Average prediction latency (ms)',title='Experiment 7 — Reranking latency only');fig.tight_layout();fig.savefig(out/'figures'/'rerank_latency.png',dpi=300);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--output-dir',type=Path,default=HERE/'outputs')
    args=ap.parse_args();root=args.root.resolve();out=args.output_dir.resolve()
    for sub in ('logs','results','figures'):(out/sub).mkdir(parents=True,exist_ok=True)
    def log(msg):
        line=f'[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}';print(line,flush=True)
        with (out/'logs'/'experiment_7_log.txt').open('a',encoding='utf-8') as f:f.write(line+'\n')
    start=time.perf_counter()
    try:
        log('EXPERIMENT 7 START — BM25 Top-50 + two cross-encoders')
        exp6=root/'Experiment-6'/'outputs'
        manifest6=json.loads((exp6/'run_manifest.json').read_text(encoding='utf-8-sig'))
        completion6=json.loads((exp6/'run_completion.json').read_text(encoding='utf-8-sig'))
        require(manifest6['experiment']==6 and manifest6['dataset_sha256']==EXPECTED_QA_HASH and manifest6['corpus_sha256']==EXPECTED_CORPUS_HASH and manifest6['qa_count']==EXPECTED_QA and manifest6['corpus_count']==EXPECTED_CORPUS and manifest6['candidate_top_n']==DEPTH,'Experiment-6 manifest mismatch.')
        require(completion6['status']=='COMPLETE' and completion6['num_queries']==EXPECTED_QA and completion6['candidate_cache_sha256']==EXPECTED_CACHE_HASH,'Experiment-6 completion mismatch.')
        qa,qa_hash=load_qa(root/'qa_pairs_multi_gold.json')
        cache=exp6/'cache'/'bm25_top200_candidates_multi_gold.jsonl'
        candidates=read_cache(cache,qa)
        wanted={cid for c in candidates for cid in c['top_chunk_ids'][:TOP_N]}
        log(f'Frozen dataset and cache hashes verified; retaining {len(wanted):,} unique Top-50 passages.')
        valid,passages=stream_corpus(root/'bnwiki_chunks.jsonl',wanted,log)
        for i,c in enumerate(candidates):validate_cached(c,i,qa[i],valid)
        require(set().union(*(set(q['gold_chunk_ids']) for q in qa))<=valid,'Missing gold IDs.')
        del valid
        frames={BASE:detail_frame(BASE,{i:baseline_record(c) for i,c in enumerate(candidates)},candidates)}
        baseline=summarize(frames[BASE]);compare_baseline(baseline,pd.read_csv(exp6/'results'/'retrieval_summary_experiment_6.csv',encoding='utf-8-sig'))
        log('All cache rows aligned; all 126 baseline metric/subset values match Experiment 6.')
        import torch
        from huggingface_hub import snapshot_download
        require(torch.cuda.is_available(),'CUDA unavailable. Use the existing CUDA virtual environment; no silent CPU fallback.')
        snapshots={m:Path(snapshot_download(repo_id=model,local_files_only=True)) for m,model in MODELS.items()}
        revisions={m:p.name for m,p in snapshots.items()}
        require(all(len(r)==40 and all(c in '0123456789abcdef' for c in r) for r in revisions.values()),'Cannot identify model snapshot revisions.')
        manifest=dict(experiment=7,dataset_sha256=qa_hash,corpus_sha256=EXPECTED_CORPUS_HASH,candidate_cache_sha256=EXPECTED_CACHE_HASH,
                      source_exp6_manifest_sha256=sha256(exp6/'run_manifest.json'),source_exp6_completion_sha256=sha256(exp6/'run_completion.json'),
                      script_sha256=sha256(Path(__file__)),qa_count=len(qa),corpus_count=EXPECTED_CORPUS,candidate_top_n=TOP_N,
                      models=MODELS,model_revisions=revisions,max_length=MAX_LENGTH,batch_size=BATCH,dtype='float32',device=torch.cuda.get_device_name(0),
                      python=platform.python_version(),torch=str(torch.__version__),transformers=importlib.metadata.version('transformers'),
                      huggingface_hub=importlib.metadata.version('huggingface-hub'),numpy=np.__version__,ks=list(KS),metrics=list(METRICS),
                      scoring='Exp2 raw logits, query+passage, dynamic padding, truncation=True, descending NumPy argsort',
                      timing_scope='CUDA-synchronized prediction only; excludes pair assembly, sorting, validation, checkpoint, warmup and model load; BM25 latency historical Top-200')
        db=open_checkpoint(out/'checkpoint.sqlite3',manifest)
        try:
            require({m for (m,) in db.execute('SELECT DISTINCT method FROM queries')}<=set(MODELS),'Unknown method in checkpoint.')
            write_json(out/'run_manifest.json',manifest)
            log(f'GPU: {manifest["device"]}; model revisions: {revisions}')
            write_csv(out/'results'/f'detailed_query_results_{BASE}.csv',frames[BASE])
            summaries=[baseline]
            write_csv(out/'results'/'retrieval_summary_experiment_7_partial.csv',baseline)
            for method in MODELS:
                records=run_method(db,method,candidates,passages,snapshots[method],torch,log)
                df=detail_frame(method,records,candidates);frames[method]=df
                write_csv(out/'results'/f'detailed_query_results_{method}.csv',df)
                summaries.append(summarize(df))
                write_csv(out/'results'/'retrieval_summary_experiment_7_partial.csv',pd.concat(summaries,ignore_index=True))
                log(f'{method}: complete; detailed CSV saved.')
            summary=pd.concat(summaries,ignore_index=True)
            require(len(summary)==9,'Expected all three methods and three evaluation subsets.')
            write_csv(out/'results'/'retrieval_summary_experiment_7.csv',summary)
            export_paired(frames,out);graphs(summary,out)
            write_json(out/'run_completion.json',dict(status='COMPLETE',num_queries=len(qa),methods=list(frames),
                       cross_encoder_pairs_per_model=len(qa)*TOP_N,total_cross_encoder_pairs=len(qa)*TOP_N*len(MODELS),
                       rerank_time_sec_by_method={m:float(frames[m].rerank_latency_ms.sum()/1000) for m in MODELS},
                       summary_sha256=sha256(out/'results'/'retrieval_summary_experiment_7.csv'),
                       detailed_sha256={m:sha256(out/'results'/f'detailed_query_results_{m}.csv') for m in frames},
                       wall_time_sec_this_run=time.perf_counter()-start))
            print(summary[['method','question_type','hit@10','recall@10','mrr@10','ndcg@10','evidence_coverage@10','complete_evidence@10']].to_string(index=False))
            log('EXPERIMENT 7 COMPLETE — both rerankers completed all questions.')
        finally:db.close()
    except Exception as exc:
        log(f'ERROR: {type(exc).__name__}: {exc}');raise


if __name__=='__main__':
    main()
