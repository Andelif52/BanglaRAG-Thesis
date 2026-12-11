#!/usr/bin/env python3
"""Experiment 10: BM25 + BGE-M3 RRF Top-50 -> BGE cross-encoder, multi-gold.
Reuse completed Experiment 6-9 rankings. No corpus encoding, BM25 or FAISS search.
Run with thesis CUDA environment. --validate-only checks inputs without GPU inference.
"""
import argparse, csv, gc, hashlib, importlib.metadata, json, math, platform, sqlite3, time, traceback
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
KS=(1,3,5,10,20,50)
DEPTH=200
TOP_N=TOP=50
RRF_K=60
BATCH=16
MAX_LENGTH=512
EXPECTED_QA=2004
EXPECTED_CORPUS=481510
EXPECTED_QA_HASH='45129c33e316485eb5c4e21aad93acc74e0009af6780c32bab9e1bc56dfbb9b2'
EXPECTED_CORPUS_HASH='6cffb9f20d82b487e53b14ac28f5bfe0ca342d137bcd02f0331af09efbc7c74a'
EXPECTED_CACHE_HASH='9ec8638b2029dee0266cd0c3f7784d32f9f83e845650b449f400129e38c0b385'
TYPES=('alternative_evidence','complementary_evidence')
METRICS=('hit','recall','precision','mrr','ndcg','evidence_coverage','complete_evidence')
SET_METRICS=('hit','recall','precision','evidence_coverage','complete_evidence')
MODEL='BAAI/bge-reranker-v2-m3'
REVISION='953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'
METHOD='Hybrid_RRF_BM25_BGE_M3_Top50_plus_BGE_Reranker'
HYBRID='Hybrid_RRF_BM25_BGE_M3'
DENSE='Dense_BGE_M3'
BASE='BM25_Top50_candidate_order'
# Sources: actual physical folder numbering, not the old report numbering.
SOURCES={
 'BM25_Top50_candidate_order':(7,50),
 'BM25_Top50_plus_mMARCO_MiniLM':(7,50),
 'BM25_Top50_plus_BGE_M3':(7,50),
 'Dense_multilingual_E5_base':(8,50),
 'Hybrid_RRF_BM25_E5_base':(8,50),
 DENSE:(8,50), HYBRID:(8,50),
 'BM25_Top100_candidate_order':(9,100),
 'BM25_Top200_candidate_order':(9,200),
 'BM25_Top100_plus_BGE_M3':(9,100),
}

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

def check_ids(ids,n,label):
    require(isinstance(ids,list) and len(ids)==n and all(isinstance(x,str) and x.strip() for x in ids) and len(set(ids))==n, f'{label}: expected {n} distinct nonempty IDs')
    return ids

def check_scores(scores,n,label):
    require(len(scores)==n and all(math.isfinite(float(x)) for x in scores),f'{label}: invalid scores')
    scores = [float(x) for x in scores]
    require(all(a+1e-8>=b for a,b in zip(scores,scores[1:])),f'{label}: scores not descending')
    return scores

def rrf(bm,dense):
    scores=defaultdict(float)
    for ids in (bm,dense):
        for j,cid in enumerate(ids,1): scores[cid]+=1/(RRF_K+j)
    # Same stable sorting and insertion order as physical Experiment-3.
    pairs=sorted(scores.items(),key=lambda x:x[1],reverse=True)[:TOP]
    return [x[0] for x in pairs],[x[1] for x in pairs]

def expdir(root,n):
    return root/f'Experiment-{n}'/'outputs'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def check_identity(row,q,i,serialized=False):
    require(int(row['qa_index'])==i and all(row[k]==q[k] for k in ('qa_id','question','answer','question_type')),f'QA alignment mismatch at {i}')
    for k in ('gold_chunk_ids','evidence_groups'):
        require((json.loads(row[k]) if serialized else row[k])==q[k],f'{k} mismatch at {i}')


def validate_prior(path,method,depth,qa,bm,summary):
    rankings=[]; metric_rows=[]
    ks=tuple(k for k in (*KS,100,200) if k<=depth)
    with path.open(encoding='utf-8-sig',newline='') as f:
        for i,row in enumerate(csv.DictReader(f)):
            require(i<len(qa),f'Extra rows in {path}')
            q=qa[i]; check_identity(row,q,i,True)
            require(row['method']==method,f'Wrong method: {path}')
            ids=check_ids(json.loads(row['retrieved_chunk_ids']),depth,f'{method} {i}')
            scores=check_scores(json.loads(row['retrieved_scores']),depth,f'{method} {i}')
            if 'rank_1_chunk_id' in row:
                require(all(row[f'rank_{j}_chunk_id']==cid and math.isclose(float(row[f'rank_{j}_score']),s,rel_tol=1e-10,abs_tol=1e-12) for j,(cid,s) in enumerate(zip(ids,scores),1)),f'Rank column mismatch {method} {i}')
            if method.startswith('BM25'):
                orig=bm[i]['top_chunk_ids'][:depth]
                require((ids==orig if method.endswith('candidate_order') else set(ids)==set(orig)),f'BM25 candidate mismatch {method} {i}')
            calc=evaluate_ranking(ids,q,ks)
            require(all(math.isclose(float(row[k]),v,rel_tol=1e-10,abs_tol=1e-12) for k,v in calc.items()),f'Individual metric mismatch {method} {i}')
            rankings.append(dict(ids=ids,scores=scores))
            metric_rows.append(dict(qa_id=q['qa_id'],question_type=q['question_type'],**calc))
    require(len(rankings)==len(qa),f'Incomplete {method}')
    frame=pd.DataFrame(metric_rows)
    selected=summary[summary.method==method]
    require(len(selected)==3 and set(selected.question_type)=={'all',*TYPES},f'Summary missing/duplicate {method}')
    for label in ('all',*TYPES):
        part=frame if label=='all' else frame[frame.question_type==label]
        s=selected[selected.question_type==label].iloc[0]
        require(int(s.num_queries)==len(part),f'Summary count mismatch {method} {label}')
        for k in ks:
            for m in METRICS:
                col=f'{m}@{k}'
                require(math.isclose(float(s[col]),float(part[col].mean()),rel_tol=1e-10,abs_tol=1e-12),f'Summary mismatch {method} {label} {col}')
    return rankings,frame


def validate_exp8_cache(path,method,qa,rankings,completion):
    digest=sha256(path)
    require(completion['candidate_cache_sha256'][path.name]==digest,f'Exp8 cache hash mismatch {path.name}')
    count=0
    with path.open(encoding='utf-8-sig') as f:
        for i,line in enumerate(f):
            require(i<len(qa),f'Extra rows {path}')
            r=json.loads(line);check_identity(r,qa[i],i)
            require(r['method']==method and r['top_chunk_ids']==rankings[i]['ids'] and np.allclose(r['top_scores'],rankings[i]['scores'],rtol=1e-10,atol=1e-12),f'Exp8 cache/CSV mismatch {method} {i}')
            count+=1
    require(count==len(qa),f'Incomplete cache {path}')
    return digest


def load_prior_results(qa,bm,summary_paths,detail_paths,log):
    summaries={n:pd.read_csv(path,encoding='utf-8-sig') for n,path in summary_paths.items()}
    rankings={}; frames={}; base=[]
    for method,(n,depth) in SOURCES.items():
        ranks,frame=validate_prior(detail_paths[method],method,depth,qa,bm,summaries[n])
        rankings[method]=ranks;frames[method]=frame
        # Preserve measured timing fields of historical methods, never relabel them as fresh measurements.
        selected=summaries[n][summaries[n].method==method].copy();selected['source_experiment']=n
        base.append(selected)
        log(f'{method}: {len(qa):,} rankings and all saved metric values verified.')
    for i in range(len(qa)):
        for dense,hybrid in ((DENSE,HYBRID),('Dense_multilingual_E5_base','Hybrid_RRF_BM25_E5_base')):
            ids,scores=rrf(bm[i]['top_chunk_ids'][:TOP],rankings[dense][i]['ids'])
            saved=rankings[hybrid][i]
            require(ids==saved['ids'] and np.allclose(scores,saved['scores'],rtol=1e-10,atol=1e-12),f'RRF reconstruction mismatch {hybrid} {i}')
    # Validate Experiment 6 at every cutoff against the independently checked Top-200 baseline.
    s6=summaries[6];f200=frames['BM25_Top200_candidate_order']
    require(len(s6)==3 and set(s6.method)=={'BM25'} and set(s6.question_type)=={'all',*TYPES},'Exp6 summary mismatch')
    for label in ('all',*TYPES):
        part=f200 if label=='all' else f200[f200.question_type==label]
        row=s6[s6.question_type==label].iloc[0]
        require(int(row.num_queries)==len(part),'Exp6 summary count mismatch')
        for k in (*KS,100,200):
            for m in METRICS:
                key=f'{m}@{k}';require(math.isclose(float(row[key]),float(part[key].mean()),rel_tol=1e-10,abs_tol=1e-12),f'Exp6 summary mismatch {label} {key}')
    log(f'All {len(qa)*2:,} E5/BGE RRF rankings reconstructed exactly; Exp6 baseline reproduced.')
    return rankings,frames,pd.concat(base,ignore_index=True)


def preflight(root,log):
    e6,e8=expdir(root,6),expdir(root,8)
    m6=read_json(e6/'run_manifest.json');c6=read_json(e6/'run_completion.json')
    require(m6['experiment']==6 and m6['dataset_sha256']==EXPECTED_QA_HASH and m6['corpus_sha256']==EXPECTED_CORPUS_HASH and m6['qa_count']==EXPECTED_QA and m6['corpus_count']==EXPECTED_CORPUS and m6['candidate_top_n']==DEPTH,'Exp6 manifest mismatch')
    require(c6['status']=='COMPLETE' and c6['num_queries']==EXPECTED_QA and c6['candidate_cache_sha256']==EXPECTED_CACHE_HASH,'Exp6 completion mismatch')
    m8=read_json(e8/'run_manifest.json');c8=read_json(e8/'run_completion.json')
    require(m8['experiment']==8 and c8['status']=='COMPLETE' and c8['num_queries']==EXPECTED_QA and set(c8['completed_phases'])=={'e5','bge'},'Exp8 incomplete or invalid')
    for phase in ('e5','bge'):
        m=m8['phases'][phase]
        require(m['dataset_sha256']==EXPECTED_QA_HASH and m['corpus_sha256']==EXPECTED_CORPUS_HASH and m['bm25_cache_sha256']==EXPECTED_CACHE_HASH,f'Exp8 {phase} provenance mismatch')
    qa,qhash=load_qa(root/'qa_pairs_multi_gold.json')
    bm=read_cache(e6/'cache'/'bm25_top200_candidates_multi_gold.jsonl',qa)
    summary_paths={n:expdir(root,n)/'results'/f'retrieval_summary_experiment_{n}.csv' for n in (6,7,8,9)}
    detail_paths={m:expdir(root,n)/'results'/f'detailed_query_results_{m}.csv' for m,(n,_) in SOURCES.items()}
    ranks,frames,base=load_prior_results(qa,bm,summary_paths,detail_paths,log)
    hashes={f'exp{n}_summary':sha256(p) for n,p in summary_paths.items()}
    hashes.update({m:sha256(p) for m,p in detail_paths.items()})
    for method in (DENSE,HYBRID):
        p=e8/'cache'/f'{method}_top50_multi_gold.jsonl'
        hashes[method+'_cache']=validate_exp8_cache(p,method,qa,ranks[method],c8)
    for n in (6,8):
        for name in ('run_manifest.json','run_completion.json'):
            hashes[f'exp{n}_{name}']=sha256(expdir(root,n)/name)
    # For reranker results, verify completion hashes where the source script exports them.
    for n in (7,9):
        p=expdir(root,n)/'run_completion.json';m=expdir(root,n)/'run_manifest.json'
        if p.is_file() and m.is_file():
            c=read_json(p);manifest=read_json(m)
            require(c['status']=='COMPLETE' and c['num_queries']==len(qa),f'Exp{n} incomplete')
            require(manifest['dataset_sha256']==EXPECTED_QA_HASH and manifest['corpus_sha256']==EXPECTED_CORPUS_HASH,f'Exp{n} provenance mismatch')
            if 'summary_sha256' in c:require(c['summary_sha256']==hashes[f'exp{n}_summary'],f'Exp{n} summary hash mismatch')
            for method,digest in c.get('detailed_sha256',{}).items():
                if method in detail_paths and SOURCES[method][0]==n:require(hashes[method]==digest,f'Exp{n} detailed hash mismatch {method}')
            hashes[f'exp{n}_manifest']=sha256(m);hashes[f'exp{n}_completion']=sha256(p)
        else:log(f'Exp{n} manifest/completion unavailable; rankings and metric consistency still verified.')
    wanted={cid for r in ranks[HYBRID] for cid in r['ids']}
    log(f'Streaming corpus; retaining {len(wanted):,} unique hybrid passages.')
    valid,passages=stream_corpus(root/'bnwiki_chunks.jsonl',wanted,log)
    for i,c in enumerate(bm):validate_cached(c,i,qa[i],valid)
    require(all(set(q['gold_chunk_ids'])<=valid for q in qa),'Missing gold IDs')
    for method,rows in ranks.items():
        require(all(set(r['ids'])<=valid for r in rows),f'Missing source candidate IDs {method}')
    info=dict(qa_count=len(qa),corpus_count=len(valid),distinct_hybrid_passages=len(wanted),rrf_exact_matches=len(qa)*2,
              input_sha256=dict(dataset=qhash,corpus=EXPECTED_CORPUS_HASH,bm25_cache=EXPECTED_CACHE_HASH,**hashes),
              checked_methods=list(ranks),candidate_top_n=TOP,rrf_k=RRF_K)
    return qa,bm,ranks,frames,base,passages,info


def validate_result(record,q,original):
    require(record['qa_id']==q['qa_id'],'Checkpoint QA mismatch')
    ids=check_ids(record['ranked_ids'],TOP,'Reranked IDs')
    check_scores(record['ranked_scores'],TOP,'Reranked scores')
    require(set(ids)==set(original['ids']),'Reranker changed candidate membership')
    require(math.isfinite(record['rerank_latency_ms']) and record['rerank_latency_ms']>=0,'Invalid timing')
    before=evaluate_ranking(original['ids'],q,(TOP,));after=evaluate_ranking(ids,q,(TOP,))
    for m in SET_METRICS:require(before[f'{m}@{TOP}']==after[f'{m}@{TOP}'],f'Full pool invariant: {m}')


def read_done(db,qa,hybrid):
    require({r[0] for r in db.execute('SELECT DISTINCT method FROM queries')}<={METHOD},'Unknown checkpoint method')
    done={}
    for i,payload in db.execute('SELECT idx,data FROM queries WHERE method=? ORDER BY idx',(METHOD,)):
        require(0<=i<len(qa),'Checkpoint index invalid')
        record=json.loads(payload);validate_result(record,qa[i],hybrid[i]);done[i]=record
    return done


def predict(model,pairs):
    scores=np.asarray(model.predict(pairs,batch_size=BATCH,show_progress_bar=False)).reshape(-1)
    require(scores.shape==(len(pairs),) and np.isfinite(scores).all(),'Unexpected CrossEncoder scores')
    return scores


def run_rerank(db,qa,hybrid,passages,model,torch,log):
    done=read_done(db,qa,hybrid)
    log(f'{len(done):,}/{len(qa):,} questions already checkpointed.')
    if len(done)==len(qa):return done
    i=next(i for i in range(len(qa)) if i not in done)
    predict(model,[[qa[i]['question'],passages[c]] for c in hybrid[i]['ids']]);torch.cuda.synchronize()
    log('Warmup and finite score checks passed; excluded from timing.')
    for i,q in enumerate(qa):
        if i in done:continue
        ids=hybrid[i]['ids'];torch.cuda.synchronize();start=time.perf_counter()
        pairs=[[q['question'],passages[c]] for c in ids]
        scores=predict(model,pairs);order=np.argsort(scores)[::-1]
        ranked=[ids[int(j)] for j in order];ss=[float(scores[j]) for j in order]
        torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
        record=dict(qa_id=q['qa_id'],ranked_ids=ranked,ranked_scores=ss,rerank_latency_ms=ms)
        validate_result(record,q,hybrid[i])
        with db:db.execute('INSERT INTO queries VALUES (?,?,?)',(METHOD,i,dumps(record)))
        done[i]=record
        if len(done)==1 or len(done)%25==0 or len(done)==len(qa):log(f'{len(done):,}/{len(qa):,} | {ms:.1f} ms | checkpoint saved')
    return done


def final_details(qa,bm,hybrid,done):
    require(len(done)==len(qa),'Incomplete final rankings')
    rows=[]
    for i,q in enumerate(qa):
        h=hybrid[i];r=done[i];validate_result(r,q,h);ids=r['ranked_ids'];scores=r['ranked_scores']
        positions={cid:j for j,cid in enumerate(ids,1)};gold_ranks={c:positions.get(c,-1) for c in q['gold_chunk_ids']}
        d=dict(method=METHOD,qa_index=i,query_index=i,qa_id=q['qa_id'],question=q['question'],answer=q['answer'],question_type=q['question_type'],
               gold_chunk_ids=dumps(q['gold_chunk_ids']),evidence_groups=dumps(q['evidence_groups']),num_gold_chunks=len(gold_ranks),num_evidence_groups=len(q['evidence_groups']),
               gold_found_rank=min((v for v in gold_ranks.values() if v>0),default=-1),gold_chunk_ranks=dumps(gold_ranks),candidate_top_n=TOP,
               original_rrf_chunk_ids=dumps(h['ids']),original_rrf_scores=dumps(h['scores']),retrieved_chunk_ids=dumps(ids),retrieved_scores=dumps(scores),
               score_type='cross_encoder_predict_default_activation',bm25_candidate_latency_ms=bm[i]['bm25_candidate_latency_ms'],rerank_latency_ms=r['rerank_latency_ms'])
        d.update(evaluate_ranking(ids,q,KS));d.update({'rrf_'+k:v for k,v in evaluate_ranking(h['ids'],q,KS).items()})
        rows.append(d)
    return pd.DataFrame(rows)


def summarize_final(frame):
    rows=[]
    for label in ('all',*TYPES):
        part=frame if label=='all' else frame[frame.question_type==label];t=part.rerank_latency_ms
        row=dict(method=METHOD,question_type=label,num_queries=len(part),candidate_top_n=TOP,source_experiment=10,reranker_model_name=MODEL,model_revision=REVISION,
                 batch_size=BATCH,max_length=MAX_LENGTH,rrf_k=RRF_K,cross_encoder_pairs=len(part)*TOP,
                 avg_cached_bm25_top200_latency_ms=float(part.bm25_candidate_latency_ms.mean()),avg_rerank_latency_ms=float(t.mean()),median_rerank_latency_ms=float(t.median()),p95_rerank_latency_ms=float(t.quantile(.95)),max_rerank_latency_ms=float(t.max()),rerank_time_sec=float(t.sum()/1000),
                 timing_scope='Cached hybrid candidates; pair construction + CUDA-synchronized CrossEncoder.predict + sorting (Exp5 scope); excludes validation, checkpoint, model load and warmup; not end-to-end')
        row.update({f'{m}@{k}':float(part[f'{m}@{k}'].mean()) for k in KS for m in METRICS});rows.append(row)
    return pd.DataFrame(rows)


def paired(frame,frames):
    rows=[]
    for baseline in (HYBRID,BASE,'BM25_Top50_plus_BGE_M3','BM25_Top100_plus_BGE_M3'):
        old=frames[baseline];require(old.qa_id.tolist()==frame.qa_id.tolist(),'Paired QA mismatch')
        for label in ('all',*TYPES):
            mask=np.ones(len(frame),dtype=bool) if label=='all' else frame.question_type.to_numpy()==label
            for k in KS:
                for m in METRICS:
                    delta=frame.loc[mask,f'{m}@{k}'].to_numpy()-old.loc[mask,f'{m}@{k}'].to_numpy()
                    rows.append(dict(method=METHOD,baseline=baseline,question_type=label,k=k,metric=m,num_queries=len(delta),mean_delta=float(delta.mean()),improved=int((delta>1e-12).sum()),worsened=int((delta< -1e-12).sum()),unchanged=int((np.abs(delta)<=1e-12).sum())))
    return pd.DataFrame(rows)


def graphs(summary,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names={BASE:'BM25',DENSE:'Dense BGE-M3',HYBRID:'Hybrid RRF BGE-M3','BM25_Top50_plus_BGE_M3':'BM25 Top-50 + BGE','BM25_Top100_plus_BGE_M3':'BM25 Top-100 + BGE',METHOD:'Hybrid RRF + BGE'}
    for label in ('all',*TYPES):
        part=summary[summary.question_type==label]
        for metric in METRICS:
            fig,ax=plt.subplots(figsize=(10,6))
            for method,name in names.items():
                row=part[part.method==method].iloc[0]
                ax.plot(range(len(KS)),[row[f'{metric}@{k}'] for k in KS],marker='o',label=name,linewidth=2.5 if method==METHOD else 1.4)
            ax.set(xlabel='Cutoff K',ylabel=metric.replace('_',' ').title(),title=f'Experiment 10 — {label.replace("_"," ").title()}: {metric.replace("_"," ").title()}@K',xticks=range(len(KS)),xticklabels=KS,ylim=(0,1.03))
            ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/f'{label}_{metric}_comparison.png',dpi=300);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=HERE.parent);ap.add_argument('--output-dir',type=Path,default=HERE/'outputs');ap.add_argument('--validate-only',action='store_true');args=ap.parse_args()
    out=args.output_dir.resolve();root=args.root.resolve();start=time.perf_counter()
    for d in ('results','logs','graphs'):(out/d).mkdir(parents=True,exist_ok=True)
    def log(msg):
        line=f'[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}';print(line,flush=True)
        with (out/'logs'/'experiment_10_log.txt').open('a',encoding='utf-8') as f:f.write(line+'\n')
    db=None
    try:
        log('EXPERIMENT 10 START — cached hybrid RRF Top-50 + BGE cross-encoder')
        qa,bm,ranks,frames,base,passages,info=preflight(root,log)
        write_json(out/'cache_validation.json',info)
        if args.validate_only:log('VALIDATION COMPLETE — no GPU inference performed.');return
        import torch
        from huggingface_hub import snapshot_download
        from sentence_transformers import CrossEncoder
        require(torch.cuda.is_available(),'CUDA unavailable. Use thesis CUDA virtual environment.')
        snapshot=Path(snapshot_download(repo_id=MODEL,revision=REVISION,local_files_only=True));require(snapshot.name==REVISION,'Unexpected model revision')
        model=CrossEncoder(str(snapshot),device='cuda',max_length=MAX_LENGTH);model.model.float();model.model.eval()
        require(next(model.model.parameters()).dtype==torch.float32,'Unexpected dtype')
        activation=getattr(model,'activation_fn',getattr(model,'default_activation_function',None))
        manifest=dict(experiment=10,inputs=info['input_sha256'],dataset_sha256=EXPECTED_QA_HASH,corpus_sha256=EXPECTED_CORPUS_HASH,qa_count=len(qa),corpus_count=EXPECTED_CORPUS,
                      script_sha256=sha256(Path(__file__)),method=METHOD,model=MODEL,model_revision=REVISION,dtype='float32',activation=type(activation).__name__,candidate_top_n=TOP,rrf_k=RRF_K,batch_size=BATCH,max_length=MAX_LENGTH,ks=list(KS),metrics=list(METRICS),
                      device=torch.cuda.get_device_name(0),python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,transformers=importlib.metadata.version('transformers'),sentence_transformers=importlib.metadata.version('sentence-transformers'),
                      timing_scope='Original Exp5 pair construction + synchronized prediction + sorting; not end-to-end')
        db=open_checkpoint(out/'checkpoint.sqlite3',manifest);write_json(out/'run_manifest.json',manifest)
        log(f'GPU: {manifest["device"]}; revision: {REVISION}; activation: {manifest["activation"]}')
        done=run_rerank(db,qa,ranks[HYBRID],passages,model,torch,log)
        frame=final_details(qa,bm,ranks[HYBRID],done);summary=summarize_final(frame);comparison=pd.concat([base,summary],ignore_index=True)
        for m in SET_METRICS:require(np.array_equal(frame[f'{m}@50'],frames[HYBRID][f'{m}@50']),'Full depth invariant failed: '+m)
        paired_df=paired(frame,frames)
        files={'detailed_query_results_experiment_10.csv':frame,'retrieval_summary_experiment_10.csv':summary,'comparison_summary_experiment_10.csv':comparison,'paired_comparison_experiment_10.csv':paired_df}
        for name,df in files.items():write_csv(out/'results'/name,df)
        graphs(comparison,out/'graphs')
        write_json(out/'run_completion.json',dict(status='COMPLETE',num_queries=len(qa),cross_encoder_pairs=len(qa)*TOP,rerank_time_sec=float(frame.rerank_latency_ms.sum()/1000),wall_time_sec_this_run=time.perf_counter()-start,output_sha256={name:sha256(out/'results'/name) for name in files},manifest_sha256=sha256(out/'run_manifest.json')))
        print(comparison[comparison.question_type=='all'][['method','hit@1','recall@10','mrr@10','ndcg@10','complete_evidence@10','recall@50']].to_string(index=False))
        log('EXPERIMENT 10 COMPLETE — all queries reranked and outputs saved.')
    except BaseException:
        log(traceback.format_exc());raise
    finally:
        if db is not None:db.close()

if __name__=='__main__':main()
