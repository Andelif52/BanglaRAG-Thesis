"""Experiment 5: cached BM25+BGE-M3 RRF top-50 -> BGE cross-encoder.
Run from Experiment-5 using the existing CUDA Python environment.
No corpus embedding or BM25 retrieval is performed. Prior inputs are read-only.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sqlite3
import time
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np

MODEL = 'BAAI/bge-reranker-v2-m3'
METHOD = 'Hybrid_RRF_BM25_BGE_M3_Top50_plus_BGE_Reranker'
NQ, NC, TOP, RRF_K, BATCH, MAX_LEN = 1957, 481510, 50, 60, 16, 512
KS = (1, 3, 5, 10, 20, 50)
HERE = Path(__file__).resolve().parent

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)

def write_csv(path, rows):
    require(bool(rows), f'No rows for {path}')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)

def rank(ids, gold):
    return ids.index(gold)+1 if gold in ids else None

def metrics(name, rankings, qa):
    ranks = [rank(ids, q['chunk_id']) for ids,q in zip(rankings,qa)]
    require(len(ranks)==len(qa) and len(rankings)==len(qa), 'Metric row count mismatch')
    out = {'method':name,'num_queries':len(qa),'candidate_top_n':len(rankings[0])}
    for k in KS:
        out[f'recall@{k}'] = sum(r is not None and r<=k for r in ranks)/len(ranks)
        out[f'mrr@{k}'] = sum(1/r for r in ranks if r is not None and r<=k)/len(ranks)
        out[f'ndcg@{k}'] = sum(1/math.log2(r+1) for r in ranks if r is not None and r<=k)/len(ranks)
    return out

def read_rows(path, is_jsonl):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return [json.loads(x) for x in f if x.strip()] if is_jsonl else list(csv.DictReader(f))

def aligned(path, qa, index_key, gold_key, is_jsonl=False):
    rows = read_rows(path,is_jsonl)
    require(len(rows)==len(qa),f'{path.name}: expected {len(qa)} rows, got {len(rows)}')
    for i,(r,q) in enumerate(zip(rows,qa)):
        require(int(r[index_key])==i, f'{path.name}: query order/index mismatch at {i}')
        require(r['question']==q['question'] and r[gold_key]==q['chunk_id'], f'{path.name}: QA mismatch at {i}')
        if 'answer' in r:
            require(r['answer']==q['answer'],f'{path.name}: answer mismatch at {i}')
        if 'qa_id' in r:
            require(str(r['qa_id'])==str(q.get('qa_id',q.get('id',i))), f'{path.name}: qa_id mismatch at {i}')
    return rows

def check_ids(ids,n,label):
    require(isinstance(ids,list) and len(ids)==n and all(isinstance(x,str) and x.strip() for x in ids) and len(set(ids))==n, f'{label}: expected {n} distinct nonempty IDs')
    return ids

def check_scores(scores,n,label):
    require(len(scores)==n and all(math.isfinite(float(x)) for x in scores),f'{label}: invalid scores')
    scores = [float(x) for x in scores]
    require(all(a+1e-8>=b for a,b in zip(scores,scores[1:])),f'{label}: scores not descending')
    return scores

def ranked_csv(rows,n,label):
    ids, scores = [], []
    for i,r in enumerate(rows):
        ids.append(check_ids([r[f'rank_{j}_chunk_id'] for j in range(1,n+1)],n,f'{label} row {i}'))
        scores.append(check_scores([r[f'rank_{j}_score'] for j in range(1,n+1)],n,f'{label} row {i}'))
    return ids,scores

def rrf(bm,dense):
    scores=defaultdict(float)
    for ids in (bm,dense):
        for j,cid in enumerate(ids,1): scores[cid]+=1/(RRF_K+j)
    # Same stable sorting and insertion order as physical Experiment-3.
    pairs=sorted(scores.items(),key=lambda x:x[1],reverse=True)[:TOP]
    return [x[0] for x in pairs],[x[1] for x in pairs]

def paths(root):
    e2=root/'Experiment-2'/'outputs'; e3=root/'Experiment-3'/'outputs'; e4=root/'Experiment-4'/'outputs'
    return dict(qa=root/'qa_pairs_clean.json', corpus=root/'bnwiki_chunks.jsonl',
        bm50=e2/'cache'/'bm25_top50_candidates.jsonl',
        bm200=e4/'cache'/'bm25_top200_candidates_experiment_4A.jsonl',
        dense=e3/'results'/'detailed_query_results_Dense_BGE_M3.csv',
        hybrid=e3/'results'/'detailed_query_results_Hybrid_RRF_BM25_BGE_M3.csv',
        rerank100=e4/'experiment_4B_bm25_top100_bge_m3'/'results'/'detailed_query_results_experiment_4B_bm25_top100_bge_m3.csv',
        rerank50=e2/'results'/'detailed_query_results_BM25_Top50_plus_BGE_M3.csv')

def preflight(p, log):
    for key,path in p.items():
        if key!='rerank50': require(path.is_file(),f'Missing {key}: {path}')
    qa=json.loads(p['qa'].read_text(encoding='utf-8-sig'))
    require(isinstance(qa,list) and len(qa)==NQ,f'Expected {NQ} QA records')
    for i,q in enumerate(qa):
        require(all(isinstance(q.get(k),str) and q[k].strip() for k in ('question','answer','chunk_id')),f'Invalid QA {i}')
    b50=aligned(p['bm50'],qa,'query_index','relevant_chunk_id',True)
    b200=aligned(p['bm200'],qa,'qa_index','gold_chunk_id',True)
    dense=aligned(p['dense'],qa,'qa_index','gold_chunk_id')
    hybrid=aligned(p['hybrid'],qa,'qa_index','gold_chunk_id')
    r100=aligned(p['rerank100'],qa,'qa_index','gold_chunk_id')
    bm=[check_ids(r['candidate_chunk_ids'],50,f'BM25-50 {i}') for i,r in enumerate(b50)]
    bm200=[check_ids(r['top_chunk_ids'],200,f'BM25-200 {i}') for i,r in enumerate(b200)]
    dids,dscores=ranked_csv(dense,50,'Dense BGE-M3')
    hids,hscores=ranked_csv(hybrid,50,'Hybrid RRF')
    rids,_=ranked_csv(r100,100,'BM25 rerank100')
    index_map={}
    for i in range(len(qa)):
        gold=qa[i]['chunk_id']
        check_scores(b50[i]['candidate_bm25_scores'],50,f'BM25-50 {i}')
        check_scores(b200[i]['top_scores'],200,f'BM25-200 {i}')
        indices=b50[i]['candidate_indices']
        require(len(indices)==50 and len(set(indices))==50,f'BM25 index list {i} invalid')
        for idx,cid in zip(indices,bm[i]):
            require(isinstance(idx,int) and 0<=idx<NC,f'Invalid BM25 index {idx}')
            require(index_map.setdefault(idx,cid)==cid,f'BM25 index mapping conflict {idx}')
        ids,ss=rrf(bm[i],dids[i])
        require(ids==hids[i] and np.allclose(ss,hscores[i],rtol=1e-7,atol=1e-10),f'RRF reconstruction mismatch at query {i}')
        require(set(rids[i])==set(bm200[i][:100]),f'BM25 rerank100 candidate set mismatch at {i}')
        for row,ids2,key in ((dense[i],dids[i],'gold_found_rank'),(hybrid[i],hids[i],'gold_found_rank'),(r100[i],rids[i],'reranked_gold_found_rank'),(b200[i],bm200[i],'gold_found_rank')):
            x=row[key]; stored=None if x is None or str(x).strip()=='' else int(float(x))
            require(stored==rank(ids2,gold),f'Saved gold rank mismatch {key}, query {i}')
    log('All 1,957 QA rows aligned; all 1,957 RRF rankings/scores reconstructed; BM25 top-100 rerank candidate sets verified.')
    rankings={'BM25_Top50':bm,'BM25_Top100':[x[:100] for x in bm200], 'BM25_Top200':bm200,
              'Dense_BGE_M3':dids,'Hybrid_RRF_BM25_BGE_M3':hids,'BM25_Top100_plus_BGE_M3':rids}
    if p['rerank50'].is_file():
        rows=aligned(p['rerank50'],qa,'query_index','relevant_chunk_id')
        rr=[]
        for i,r in enumerate(rows):
            ids=check_ids(json.loads(r['retrieved_chunk_ids']),50,f'BM25 rerank50 {i}')
            require(set(ids)==set(bm[i]),f'BM25 rerank50 candidate mismatch {i}')
            rr.append(ids)
        rankings['BM25_Top50_plus_BGE_M3']=rr
    else:
        log('Optional Experiment-2 reranked CSV unavailable; omit that comparator from generated tables.')
    base=[metrics(name,ids,qa) for name,ids in rankings.items()]
    # Historical report values rounded to four decimals; compare exact implied hit counts.
    checks=[('BM25_Top50',50,.7701),('Dense_BGE_M3',50,.8462),('Hybrid_RRF_BM25_BGE_M3',50,.9142),('Hybrid_RRF_BM25_BGE_M3',10,.7808),('BM25_Top100_plus_BGE_M3',1,.5233),('BM25_Top100_plus_BGE_M3',10,.7655),('BM25_Top100',100,.8155),('BM25_Top200',200,.8447)]
    for name,k,expected in checks:
        count=sum(q['chunk_id'] in ids[:k] for ids,q in zip(rankings[name],qa))
        require(count==round(expected*len(qa)),f'Historical metric mismatch {name} recall@{k}: {count}/{len(qa)}, expected approximately {expected}')
    for row in base:
        name=row['method']; row['candidate_recall']=sum(q['chunk_id'] in ids for ids,q in zip(rankings[name],qa))/len(qa)
        row['timing_scope']='historical rankings; no latency remeasurement'
    # All candidate IDs checked; keep text only for the 50 hybrid candidates per query.
    needed=set(c for ids in hids for c in ids)
    all_needed=set(q['chunk_id'] for q in qa)
    for rankings_list in rankings.values(): all_needed.update(c for ids in rankings_list for c in ids)
    seen=set(); texts={}; h=hashlib.sha256(); count=0
    log(f'Streaming corpus; retaining only {len(needed):,} distinct hybrid passages...')
    with p['corpus'].open('rb') as f:
        for line in f:
            h.update(line)
            if not line.strip(): continue
            obj=json.loads(line); cid=obj['chunk_id']
            require(isinstance(cid,str) and cid and cid not in seen,f'Duplicate/invalid corpus ID: {cid}')
            seen.add(cid)
            if count in index_map: require(index_map[count]==cid,f'BM25 corpus row mapping mismatch at {count}')
            if cid in needed:
                text=obj['text']; require(isinstance(text,str) and text.strip(),f'Empty candidate passage {cid}')
                texts[cid]=text
            count+=1
            if count%100000==0: log(f'Corpus rows checked: {count:,}')
    require(count==NC,f'Expected {NC} corpus chunks, got {count}')
    missing=all_needed-seen
    require(not missing,f'{len(missing)} referenced chunks absent, examples: {list(missing)[:5]}')
    require(len(texts)==len(needed),'Missing hybrid candidate text')
    log('Corpus and all referenced candidate IDs verified; historical metrics reproduced.')
    sig={key:sha(path) for key,path in p.items() if path.is_file() and key!='corpus'}; sig['corpus']=h.hexdigest()
    info={'queries':len(qa),'corpus_chunks':count,'distinct_hybrid_passages':len(needed),
          'rrf_exact_matches':len(qa),'bm25_top50_vs_top200_prefix_set_differences':sum(set(a)!=set(b[:50]) for a,b in zip(bm,bm200)),
          'sha256':sig,'source_paths':{k:str(v) for k,v in p.items() if v.is_file()},'historical_metrics':base}
    return qa,hids,hscores,texts,base,info

def checkpoint(dbpath, manifest):
    con=sqlite3.connect(dbpath,timeout=10)
    con.execute('PRAGMA synchronous=FULL')
    con.execute('CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, data TEXT NOT NULL)')
    con.execute('CREATE TABLE IF NOT EXISTS results (qa_index INTEGER PRIMARY KEY, data TEXT NOT NULL)')
    value=json.dumps(manifest,sort_keys=True,ensure_ascii=False)
    old=con.execute('SELECT data FROM config WHERE id=1').fetchone()
    if old is None:
        con.execute('INSERT INTO config VALUES (1,?)',(value,)); con.commit()
    else: require(old[0]==value,'Checkpoint configuration or source hashes differ. Use a new --output directory; do not mix runs.')
    return con

def validate_saved(i,row,qa,hids):
    require(0<=i<len(qa) and row['qa_index']==i and row['question']==qa[i]['question'] and row['gold_chunk_id']==qa[i]['chunk_id'],f'Checkpoint QA mismatch {i}')
    ids=check_ids(row['reranked_ids'],50,f'Checkpoint {i}')
    require(set(ids)==set(hids[i]),f'Checkpoint candidate mismatch {i}')
    check_scores(row['reranked_scores'],50,f'Checkpoint {i}')
    require(math.isfinite(row['rerank_latency_ms']) and row['rerank_latency_ms']>=0,f'Invalid timing {i}')

def graphs(out, summary, log):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names={'BM25_Top50':'BM25 top-50','BM25_Top100_plus_BGE_M3':'BM25 top-100 + reranker','BM25_Top50_plus_BGE_M3':'BM25 top-50 + reranker','Dense_BGE_M3':'Dense BGE-M3','Hybrid_RRF_BM25_BGE_M3':'Hybrid RRF',METHOD:'Hybrid RRF + reranker'}
    for metric in ('recall','mrr','ndcg'):
        fig,ax=plt.subplots(figsize=(10,6))
        for row in summary:
            if row['method'] in names:
                ax.plot(KS,[row[f'{metric}@{k}'] for k in KS],marker='o',label=names[row['method']])
        ax.set(xlabel='K',ylabel=metric.upper(),title=f'Experiment 5: {metric.upper()} at K',ylim=(0,1),xticks=KS)
        ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{metric}_comparison.png',dpi=180); plt.close(fig)
    log('Comparison graphs saved.')

def export(out,qa,hids,hscores,base,rows,log):
    results=out/'results'; results.mkdir(exist_ok=True)
    final=[rows[i]['reranked_ids'] for i in range(len(qa))]
    new=metrics(METHOD,final,qa)
    old=next(x for x in base if x['method']=='Hybrid_RRF_BM25_BGE_M3')
    require(new['recall@50']==old['recall@50'],'Candidate recall changed after reranking')
    times=np.asarray([rows[i]['rerank_latency_ms'] for i in range(len(qa))])
    new.update(candidate_recall=new['recall@50'],reranker_model=MODEL,batch_size=BATCH,max_length=MAX_LEN,
        cross_encoder_pairs=len(qa)*TOP,rerank_time_sec=float(times.sum()/1000),avg_rerank_latency_ms=float(times.mean()),median_rerank_latency_ms=float(np.median(times)),p95_rerank_latency_ms=float(np.percentile(times,95)),timing_scope='cached candidates; pair construction + synchronized prediction + sorting; excludes disk/validation/checkpoint/model load and warmup')
    details=[]; comparisons={}
    for i,q in enumerate(qa):
        row=rows[i]; gold=q['chunk_id']; a=rank(hids[i],gold); b=rank(final[i],gold)
        d=dict(method=METHOD,qa_index=i,qa_id=q.get('qa_id',q.get('id',i)),question=q['question'],answer=q['answer'],gold_chunk_id=gold,rrf_gold_found_rank=a,reranked_gold_found_rank=b,rerank_latency_ms=row['rerank_latency_ms'])
        for j in range(TOP):
            d[f'rrf_rank_{j+1}_chunk_id']=hids[i][j]; d[f'rrf_rank_{j+1}_score']=hscores[i][j]
            d[f'rank_{j+1}_chunk_id']=final[i][j]; d[f'rank_{j+1}_score']=row['reranked_scores'][j]
        for k in KS:
            d[f'rrf_hit@{k}']=int(a is not None and a<=k); d[f'hit@{k}']=int(b is not None and b<=k)
        details.append(d)
    for k in KS:
        gains=sum(d[f'hit@{k}']>d[f'rrf_hit@{k}'] for d in details)
        losses=sum(d[f'hit@{k}']<d[f'rrf_hit@{k}'] for d in details)
        comparisons[str(k)]={'gained_hits':gains,'lost_hits':losses,'unchanged':len(qa)-gains-losses,'recall_delta':new[f'recall@{k}']-old[f'recall@{k}'],'mrr_delta':new[f'mrr@{k}']-old[f'mrr@{k}'],'ndcg_delta':new[f'ndcg@{k}']-old[f'ndcg@{k}']}
    summary=base+[new]
    write_csv(results/'detailed_query_results_experiment_5.csv',details)
    write_csv(results/'retrieval_summary_experiment_5.csv',[new])
    write_csv(results/'comparison_summary_experiment_5.csv',summary)
    atomic_json(results/'paired_comparison_experiment_5.json',comparisons)
    log(f'Final metrics: {json.dumps(new)}')
    log(f'Paired Top-10: {comparisons["10"]}')
    g=out/'graphs'; g.mkdir(exist_ok=True)
    try: graphs(g,summary,log)
    except Exception as e: log(f'Graph generation failed (numeric results saved): {e}')
    log('EXPERIMENT 5 COMPLETE')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=HERE.parent); ap.add_argument('--output',type=Path,default=HERE/'outputs'); ap.add_argument('--validate-only',action='store_true'); args=ap.parse_args()
    out=args.output.resolve(); (out/'logs').mkdir(parents=True,exist_ok=True)
    logfile=out/'logs'/'experiment_5_log.txt'
    def log(msg):
        line=f'[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}'
        print(line,flush=True)
        with logfile.open('a',encoding='utf-8') as f: f.write(line+'\n')
    con=None
    try:
        log('Experiment 5 starting. Physical Experiment-3 = dense/RRF; physical Experiment-4 = BM25 depth/rerank.')
        qa,hids,hscores,texts,base,info=preflight(paths(args.root.resolve()),log)
        atomic_json(out/'cache_validation.json',info)
        if args.validate_only: log('VALIDATION COMPLETE; no GPU inference performed.'); return
        import torch
        import sentence_transformers
        import transformers
        from sentence_transformers import CrossEncoder
        require(torch.cuda.is_available(),'CUDA unavailable. Use existing CUDA-enabled venv-py311; CPU fallback disabled.')
        log(f'GPU: {torch.cuda.get_device_name(0)} | torch: {torch.__version__} | sentence-transformers: {sentence_transformers.__version__} | transformers: {transformers.__version__}')
        model=CrossEncoder(MODEL,device='cuda',max_length=MAX_LEN)
        model.model.eval()
        revision=getattr(model.model.config,'_commit_hash',None)
        log(f'Model: {MODEL} | resolved revision: {revision} | max_length={MAX_LEN} | batch={BATCH}')
        manifest={'inputs':info['sha256'],'model':MODEL,'revision':revision,'max_length':MAX_LEN,'batch':BATCH,'top_n':TOP,'rrf_k':RRF_K,'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'transformers':transformers.__version__,'sentence_transformers':sentence_transformers.__version__,'numpy':np.__version__,'python':platform.python_version(),'dtype':str(next(model.model.parameters()).dtype),'script_sha256':sha(Path(__file__))}
        con=checkpoint(out/'checkpoint.sqlite3',manifest)
        atomic_json(out/'run_manifest.json',manifest)
        rows={i:json.loads(data) for i,data in con.execute('SELECT qa_index,data FROM results')}
        for i,row in rows.items(): validate_saved(i,row,qa,hids)
        log(f'Resuming from {len(rows):,}/{len(qa):,} completed queries.')
        if len(rows)<len(qa):
            # Warmup outside measured latency, same batch size and candidate count.
            i=next(i for i in range(len(qa)) if i not in rows)
            warm=np.asarray(model.predict([[qa[i]['question'],texts[c]] for c in hids[i]],batch_size=BATCH,show_progress_bar=False)).reshape(-1)
            require(warm.size==TOP and np.isfinite(warm).all(),'Unexpected warmup score shape or nonfinite scores')
            torch.cuda.synchronize(); log('GPU warmup and score checks passed.')
        for i,q in enumerate(qa):
            if i in rows: continue
            torch.cuda.synchronize(); t=time.perf_counter()
            pairs=[[q['question'],texts[cid]] for cid in hids[i]]
            scores=np.asarray(model.predict(pairs,batch_size=BATCH,show_progress_bar=False)).reshape(-1)
            require(scores.size==TOP and np.isfinite(scores).all(),f'Unexpected score shape/nonfinite scores at {i}')
            # Match previous BM25 Top100 CrossEncoder argsort implementation.
            order=np.argsort(scores)[::-1]; ids=[hids[i][int(j)] for j in order]; ss=[float(scores[j]) for j in order]
            torch.cuda.synchronize(); elapsed=(time.perf_counter()-t)*1000
            row={'qa_index':i,'question':q['question'],'gold_chunk_id':q['chunk_id'],'reranked_ids':ids,'reranked_scores':ss,'rerank_latency_ms':elapsed}
            validate_saved(i,row,qa,hids)
            with con: con.execute('INSERT INTO results VALUES (?,?)',(i,json.dumps(row,ensure_ascii=False,allow_nan=False)))
            rows[i]=row
            if len(rows)%25==0 or len(rows)==1 or len(rows)==len(qa):
                log(f'Completed {len(rows):,}/{len(qa):,} | latest rerank {elapsed:.1f} ms | checkpoint committed')
        export(out,qa,hids,hscores,base,rows,log)
    except BaseException:
        log(traceback.format_exc()); raise
    finally:
        if con is not None: con.close()

if __name__=='__main__': main()
