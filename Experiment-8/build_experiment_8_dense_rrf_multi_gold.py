#!/usr/bin/env python3
"""Experiment 8: full-corpus E5/BGE dense retrieval and BM25 RRF, multiple gold.
Reuse physical Experiment-3 indexes and Experiment-6 candidate cache.
No corpus re-encoding, BM25 scoring or cross-encoder reranking.
Run from Experiment-8 using the established Python environment.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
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
RRF_K = 60
CONFIGS = {
    'e5': dict(model='intfloat/multilingual-e5-base', query_prefix='query: ', passage_prefix='passage: ', dim=768, dense='Dense_multilingual_E5_base', hybrid='Hybrid_RRF_BM25_E5_base'),
    'bge': dict(model='BAAI/bge-m3', query_prefix='', passage_prefix='', dim=1024, dense='Dense_BGE_M3', hybrid='Hybrid_RRF_BM25_BGE_M3'),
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


def stream_corpus(path, log):
    """Verify corpus bytes, preserve full ID order, retain only 16 probe texts."""
    probe_indices = set(np.linspace(0, EXPECTED_CORPUS-1, 16, dtype=int).tolist())
    ids, samples, h = [], {}, hashlib.sha256()
    with path.open('rb') as f:
        for raw in f:
            h.update(raw)
            if not raw.strip():
                continue
            obj = json.loads(raw.decode('utf-8'))
            i = len(ids)
            ids.append(obj['chunk_id'])
            if i in probe_indices:
                samples[i] = obj['text']
            if len(ids) % 100000 == 0:
                log(f'Checked {len(ids):,} corpus rows')
    require(len(ids) == EXPECTED_CORPUS and len(set(ids)) == len(ids), 'Corpus count/unique IDs mismatch.')
    require(h.hexdigest() == EXPECTED_CORPUS_HASH, 'Corpus hash mismatch.')
    return ids, samples


def ranking_valid(ids, scores, valid_ids):
    require(len(ids) == len(scores) == TOP_N and len(set(ids)) == TOP_N, 'Wrong ranking size or duplicates.')
    require(set(ids) <= valid_ids, 'Unknown retrieved chunk ID.')
    require(all(math.isfinite(x) for x in scores) and all(a >= b for a,b in zip(scores,scores[1:])), 'Nonfinite or unsorted scores.')


def reciprocal_rank_fusion(bm25_ids, dense_ids, rrf_k=RRF_K, top_k=TOP_N):
    # Exact insertion order and stable descending sort of physical Experiment 3.
    from collections import defaultdict
    scores = defaultdict(float)
    for rank, cid in enumerate(bm25_ids, 1):
        scores[cid] += 1.0/(rrf_k+rank)
    for rank, cid in enumerate(dense_ids, 1):
        scores[cid] += 1.0/(rrf_k+rank)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [cid for cid, _ in ranked], [float(score) for _, score in ranked]


def detail_frame(method, candidates, rankings, score_type):
    require(len(candidates)==len(rankings), 'Incomplete ranking list.')
    rows=[]
    for i,(c,r) in enumerate(zip(candidates, rankings)):
        ids,scores=r['retrieved_chunk_ids'],r['scores']
        require(r['qa_id']==c['qa_id'], 'Ranking QA alignment failure.')
        positions={cid:j for j,cid in enumerate(ids,1)}
        ranks={cid:positions.get(cid,-1) for cid in c['gold_chunk_ids']}
        d=dict(method=method, qa_index=i, query_index=i, qa_id=c['qa_id'], question=c['question'],
               answer=c['answer'], question_type=c['question_type'], gold_chunk_ids=dumps(c['gold_chunk_ids']),
               evidence_groups=dumps(c['evidence_groups']), num_gold_chunks=len(ranks),
               num_evidence_groups=len(c['evidence_groups']), gold_found_rank=min((x for x in ranks.values() if x>0),default=-1),
               gold_chunk_ranks=dumps(ranks), retrieved_chunk_ids=dumps(ids), retrieved_scores=dumps(scores),
               score_type=score_type, bm25_candidate_latency_ms=c['bm25_candidate_latency_ms'])
        d.update(evaluate_ranking(ids,c))
        # Preserve original Exp3 rank_N_chunk_id / rank_N_score columns, too.
        for j,(cid,score) in enumerate(zip(ids,scores),1):
            d[f'rank_{j}_chunk_id']=cid; d[f'rank_{j}_score']=score
        rows.append(d)
    return pd.DataFrame(rows)


def summarize(df, metadata):
    result=[]
    for label in ('all',*TYPES):
        part=df if label=='all' else df[df.question_type==label]
        row=dict(method=df.method.iloc[0],question_type=label,num_queries=len(part),candidate_top_n=TOP_N,**metadata)
        row['avg_cached_bm25_top200_latency_ms']=float(part.bm25_candidate_latency_ms.mean())
        for k in KS:
            for m in METRICS:
                row[f'{m}@{k}']=float(part[f'{m}@{k}'].mean())
        result.append(row)
    return result


def verify_baseline(rows, source):
    old=pd.read_csv(source)
    for row in rows:
        matches=old[(old.method=='BM25') & (old.question_type==row['question_type'])]
        require(len(matches)==1 and int(matches.iloc[0].num_queries)==row['num_queries'],'Experiment 6 summary alignment mismatch.')
        for k in KS:
            for m in METRICS:
                col=f'{m}@{k}'
                require(math.isclose(float(matches.iloc[0][col]),row[col],rel_tol=1e-10,abs_tol=1e-12), f'BM25 summary mismatch: {row["question_type"]} {col}')


def encode(model, texts, faiss, torch, progress=False):
    # Original Experiment 3 uses model.encode followed by FAISS L2 normalization.
    x=model.encode(texts,batch_size=BATCH,show_progress_bar=progress,convert_to_numpy=True,normalize_embeddings=False)
    x=np.ascontiguousarray(x,dtype=np.float32)
    require(x.ndim==2 and len(x)==len(texts) and np.isfinite(x).all(),'Invalid embeddings.')
    require(np.all(np.linalg.norm(x,axis=1)>0),'Zero embedding.')
    faiss.normalize_L2(x)
    torch.cuda.synchronize()
    return x


def verify_index(index, embeddings, dim, faiss, log):
    require(isinstance(index,faiss.IndexFlatIP) and index.metric_type==faiss.METRIC_INNER_PRODUCT,'Expected original CPU IndexFlatIP.')
    require(index.ntotal==EXPECTED_CORPUS and index.d==dim,'FAISS shape mismatch.')
    require(embeddings.shape==(EXPECTED_CORPUS,dim) and embeddings.dtype==np.float32,'Saved embedding shape/dtype mismatch.')
    for start in range(0,EXPECTED_CORPUS,8192):
        n=min(8192,EXPECTED_CORPUS-start)
        block=embeddings[start:start+n]
        actual=index.reconstruct_n(start,n)
        require(np.isfinite(block).all() and np.array_equal(actual,block),f'FAISS vs saved embedding mismatch at rows {start}:{start+n}.')
        norms=np.linalg.norm(block,axis=1)
        require(np.all(np.abs(norms-1.0)<=1e-3),f'Non-unit corpus vectors at {start}:{start+n}.')
    log(f'All {EXPECTED_CORPUS:,} FAISS vectors exactly match saved normalized embeddings.')


def validate_phase(payload, manifest, candidates, valid_ids):
    require(payload['manifest']==manifest,'Phase checkpoint provenance mismatch. Use a new output directory if inputs changed.')
    rows=payload['dense_rankings']
    require(len(rows)==len(candidates),'Incomplete dense phase checkpoint.')
    for r,c in zip(rows,candidates):
        require(r['qa_id']==c['qa_id'],'Dense checkpoint QA mismatch.')
        ranking_valid(r['retrieved_chunk_ids'],r['scores'],valid_ids)
        require(all(-1.001<=x<=1.001 for x in r['scores']),'Dense cosine outside valid range.')
    for key in ('query_encode_time_sec','dense_search_time_sec','index_load_time_sec','probe_min_cosine'):
        require(math.isfinite(payload['timing'][key]) and payload['timing'][key]>=0,f'Invalid checkpoint timing: {key}')
    return rows


def run_phase(phase,root,out,candidates,ids,samples,valid_ids,torch,faiss,log):
    from sentence_transformers import SentenceTransformer
    from huggingface_hub import snapshot_download
    cfg=CONFIGS[phase]
    old=root/'Experiment-3'/'outputs'
    index_path=old/'indexes'/f'faiss_index_{phase}.index'
    emb_path=old/'embeddings'/f'corpus_embeddings_{phase}.npy'
    ids_path=old/'embeddings'/f'corpus_chunk_ids_{phase}.json'
    for p in (index_path,emb_path,ids_path):
        require(p.is_file(),f'Missing original Experiment-3 artifact: {p}')
    require(json.loads(ids_path.read_text(encoding='utf-8-sig'))==ids,'Original dense chunk IDs/order differ from current corpus.')
    # Local checkpoint only; never silently download a new revision.
    snapshot=Path(snapshot_download(repo_id=cfg['model'],local_files_only=True))
    log(f'{phase}: checking artifact hashes; model snapshot {snapshot.name}')
    manifest=dict(experiment=8,phase=phase,config=cfg,model_revision=snapshot.name,
                  dataset_sha256=EXPECTED_QA_HASH,corpus_sha256=EXPECTED_CORPUS_HASH,bm25_cache_sha256=EXPECTED_CACHE_HASH,
                  index_sha256=sha256(index_path),embeddings_sha256=sha256(emb_path),chunk_ids_sha256=sha256(ids_path),
                  script_sha256=sha256(Path(__file__)),batch_size=BATCH,max_seq_length=MAX_LENGTH,
                  rrf_k=RRF_K,top_n=TOP_N,ks=list(KS),metrics=list(METRICS),
                  torch=str(torch.__version__),faiss=str(faiss.__version__),numpy=np.__version__,
                  sentence_transformers=importlib.metadata.version('sentence-transformers'),
                  transformers=importlib.metadata.version('transformers'),gpu=torch.cuda.get_device_name(0),
                  faiss_cpu_threads=faiss.omp_get_max_threads(),python=platform.python_version())
    ckpt=out/'cache'/f'dense_phase_{phase}.json'
    if ckpt.exists():
        payload=json.loads(ckpt.read_text(encoding='utf-8'))
        validate_phase(payload,manifest,candidates,valid_ids)
        log(f'{phase}: complete validated dense phase checkpoint reused.')
        return payload
    log(f'{phase}: loading existing CPU FAISS index (no corpus encoding).')
    start=time.perf_counter();index=faiss.read_index(str(index_path));load_sec=time.perf_counter()-start
    saved=np.load(emb_path,mmap_mode='r',allow_pickle=False)
    verify_index(index,saved,cfg['dim'],faiss,log)
    log(f'{phase}: loading local model {cfg["model"]}.')
    model=SentenceTransformer(str(snapshot),device='cuda',local_files_only=True)
    model.max_seq_length=MAX_LENGTH
    model.eval()
    require(model.get_sentence_embedding_dimension()==cfg['dim'],'Unexpected embedding model dimension.')
    require(next(model.parameters()).dtype==torch.float32,'Unexpected model dtype; original FP32 configuration expected.')
    try:
        # Sample re-encoding is a compatibility check, not corpus re-encoding.
        probe_indices=sorted(samples)
        probe_texts=[cfg['passage_prefix']+samples[i].replace('\n',' ').strip() for i in probe_indices]
        probe=encode(model,probe_texts,faiss,torch)
        stored=np.asarray(saved[probe_indices],dtype=np.float32)
        cosine=(probe*stored).sum(axis=1)/(np.linalg.norm(probe,axis=1)*np.linalg.norm(stored,axis=1))
        min_cos=float(cosine.min()); mean_cos=float(cosine.mean())
        log(f'{phase}: 16 corpus probe minimum cosine={min_cos:.8f}; mean={mean_cos:.8f}')
        require(min_cos>=0.999,'Current encoder does not reproduce sampled original corpus embeddings (cosine < 0.999). Check original revision/settings; do not rebuild automatically.')
        del saved,probe,stored
        questions=[cfg['query_prefix']+q['question'].replace('\n',' ').strip() for q in candidates]
        log(f'{phase}: encoding {len(questions):,} new questions on CUDA.')
        torch.cuda.synchronize();start=time.perf_counter()
        queries=encode(model,questions,faiss,torch,progress=True)
        encode_sec=time.perf_counter()-start
        require(queries.shape==(len(candidates),cfg['dim']),'Query embedding dimension mismatch.')
        log(f'{phase}: searching entire {len(ids):,}-chunk CPU index, top {TOP_N}.')
        start=time.perf_counter(); scores,indices=index.search(queries,TOP_N);search_sec=time.perf_counter()-start
        require(scores.shape==indices.shape==(len(candidates),TOP_N),'FAISS output shape mismatch.')
        require(np.all(indices>=0) and np.all(indices<len(ids)),'Invalid FAISS row index.')
        dense=[dict(qa_id=c['qa_id'],retrieved_chunk_ids=[ids[int(j)] for j in ir],scores=[float(s) for s in sr])
               for c,ir,sr in zip(candidates,indices,scores)]
        payload=dict(manifest=manifest,dense_rankings=dense,timing=dict(query_encode_time_sec=encode_sec,
                     dense_search_time_sec=search_sec,index_load_time_sec=load_sec,probe_min_cosine=min_cos,probe_mean_cosine=mean_cos))
        validate_phase(payload,manifest,candidates,valid_ids)
        write_json(ckpt,payload)
        log(f'{phase}: dense phase checkpoint saved. Encoding {encode_sec:.2f}s; FAISS search {search_sec:.2f}s.')
        return payload
    finally:
        del model,index
        gc.collect();torch.cuda.empty_cache()


def export_cache(path, candidates, rankings, method):
    tmp=path.with_suffix('.jsonl.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        for c,r in zip(candidates,rankings):
            row={k:c[k] for k in ('qa_index','qa_id','question','answer','question_type','gold_chunk_ids','evidence_groups','bm25_candidate_latency_ms')}
            row.update(method=method,top_chunk_ids=r['retrieved_chunk_ids'],top_scores=r['scores'])
            f.write(dumps(row)+'\n')
    tmp.replace(path)


def export_phase(phase,payload,candidates,valid_ids,out,log):
    cfg=CONFIGS[phase]; dense=payload['dense_rankings']; t=payload['timing'];start=time.perf_counter()
    fused=[]
    for c,r in zip(candidates,dense):
        ids,scores=reciprocal_rank_fusion(c['top_chunk_ids'][:TOP_N],r['retrieved_chunk_ids'])
        ranking_valid(ids,scores,valid_ids)
        fused.append(dict(qa_id=c['qa_id'],retrieved_chunk_ids=ids,scores=scores))
    fusion_sec=time.perf_counter()-start
    n=len(candidates); common=dict(phase=phase,model_name=cfg['model'],corpus_size=EXPECTED_CORPUS,index_reused=True,
        corpus_encode_time_sec=0.0,index_build_time_sec=0.0,index_load_time_sec=t['index_load_time_sec'],
        query_encode_time_sec=t['query_encode_time_sec'],dense_search_time_sec=t['dense_search_time_sec'],
        avg_query_encode_latency_ms=t['query_encode_time_sec']*1000/n,avg_dense_search_latency_ms=t['dense_search_time_sec']*1000/n,
        probe_min_cosine=t['probe_min_cosine'])
    dense_ms=(t['query_encode_time_sec']+t['dense_search_time_sec'])*1000/n
    frames={}; summaries=[]
    for method,rankings,kind in [(cfg['dense'],dense,'cosine_similarity'),(cfg['hybrid'],fused,'rrf')]:
        df=detail_frame(method,candidates,rankings,kind); frames[method]=df
        meta=dict(common,rrf_k=RRF_K if kind=='rrf' else None,rrf_fusion_time_sec=fusion_sec if kind=='rrf' else 0.0,
                  avg_rrf_fusion_latency_ms=fusion_sec*1000/n if kind=='rrf' else 0.0,
                  avg_total_dense_latency_ms=dense_ms,
                  avg_total_dense_plus_rrf_latency_ms=dense_ms+fusion_sec*1000/n if kind=='rrf' else None,
                  timing_scope='Amortized full-batch query encoding + CPU FAISS search'+(' + RRF fusion/validation; BM25 cached and excluded' if kind=='rrf' else '')+'; not online per-query latency; excludes model/index load and probes')
        summaries.extend(summarize(df,meta))
        write_csv(out/'results'/f'detailed_query_results_{method}.csv',df)
        export_cache(out/'cache'/f'{method}_top50_multi_gold.jsonl',candidates,rankings,method)
    write_csv(out/'results'/f'retrieval_summary_experiment_8_{phase}.csv',pd.DataFrame(summaries))
    log(f'{phase}: dense and RRF results saved.')
    return frames,summaries


def graphs(summary,out):
    names={BASE:'BM25'}
    for cfg in CONFIGS.values():
        short='E5' if cfg['dim']==768 else 'BGE-M3'
        names.update({cfg['dense']:short,cfg['hybrid']:f'BM25 + {short} RRF'})
    for label in ('all',*TYPES):
        part=summary[summary.question_type==label]
        for m in METRICS:
            fig,ax=plt.subplots(figsize=(10,5.5))
            for _,r in part.iterrows():
                ax.plot(range(len(KS)),[r[f'{m}@{k}'] for k in KS],marker='o',label=names[r.method])
            ax.set(xticks=range(len(KS)),xticklabels=KS,ylim=(0,1.03),xlabel='Cutoff K',ylabel=m.replace('_',' ').title(),title=f'Experiment 8 — {label.replace("_"," ").title()}: {m.replace("_"," ").title()}@K')
            ax.grid(axis='y',alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/'graphs'/f'{label}_{m}_at_k.png',dpi=300);plt.close(fig)


def paired(frames,out):
    base=frames[BASE]; rows=[]
    for method,df in frames.items():
        if method==BASE:continue
        require(df.qa_id.tolist()==base.qa_id.tolist(),'Paired QA alignment mismatch.')
        for label in ('all',*TYPES):
            mask=np.ones(len(base),dtype=bool) if label=='all' else base.question_type.to_numpy()==label
            for k in KS:
                for m in METRICS:
                    d=df.loc[mask,f'{m}@{k}'].to_numpy()-base.loc[mask,f'{m}@{k}'].to_numpy()
                    rows.append(dict(method=method,question_type=label,k=k,metric=m,num_queries=len(d),mean_delta=float(d.mean()),improved=int((d>1e-12).sum()),worsened=int((d< -1e-12).sum()),unchanged=int((np.abs(d)<=1e-12).sum())))
    write_csv(out/'results'/'paired_comparison_experiment_8.csv',pd.DataFrame(rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path,default=HERE/'outputs')
    parser.add_argument('--phase',choices=['both','e5','bge'],default='both')
    args=parser.parse_args();root=args.root.resolve();out=args.output.resolve()
    for d in ('cache','results','logs','graphs'):(out/d).mkdir(parents=True,exist_ok=True)
    def log(msg):
        line=f'[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}'
        print(line,flush=True)
        with (out/'logs'/'experiment_8_log.txt').open('a',encoding='utf-8') as f:f.write(line+'\n')
    start=time.perf_counter()
    log('EXPERIMENT 8 START — physical Experiment-3 dense/RRF, multiple gold.')
    qa,_=load_qa(root/'qa_pairs_multi_gold.json')
    exp6=root/'Experiment-6'/'outputs'
    cache_path=exp6/'cache'/'bm25_top200_candidates_multi_gold.jsonl'
    candidates=read_cache(cache_path,qa)
    previous=json.loads((exp6/'run_completion.json').read_text(encoding='utf-8-sig'))
    require(previous['status']=='COMPLETE' and previous['num_queries']==len(qa) and previous['candidate_cache_sha256']==EXPECTED_CACHE_HASH,'Experiment 6 completion/cache mismatch.')
    ids,samples=stream_corpus(root/'bnwiki_chunks.jsonl',log);valid_ids=set(ids)
    for i,(c,q) in enumerate(zip(candidates,qa)):
        validate_cached(c,i,q,valid_ids)
        require(set(q['gold_chunk_ids'])<=valid_ids,'Missing gold chunk.')
    base_rankings=[dict(qa_id=c['qa_id'],retrieved_chunk_ids=c['top_chunk_ids'][:TOP_N],scores=c['top_scores'][:TOP_N]) for c in candidates]
    base=detail_frame(BASE,candidates,base_rankings,'bm25')
    base_summary=summarize(base,dict(phase='baseline',model_name='BM25',corpus_size=EXPECTED_CORPUS,index_reused=True,timing_scope='Experiment 6 cached Top-200 historical retrieval; no new BM25 scoring.'))
    verify_baseline(base_summary,exp6/'results'/'retrieval_summary_experiment_6.csv')
    log('All QA/cache rows aligned; all 126 BM25 baseline summary metrics match Experiment 6.')
    write_csv(out/'results'/f'detailed_query_results_{BASE}.csv',base)
    import torch,faiss
    require(torch.cuda.is_available(),'CUDA unavailable: use the original GPU virtual environment.')
    log(f'GPU: {torch.cuda.get_device_name(0)}; CPU FAISS threads: {faiss.omp_get_max_threads()}')
    frames={BASE:base}; summary=list(base_summary); manifests={};timings={}
    # A previously completed phase is validated and included when running the other phase.
    for phase in CONFIGS:
        if args.phase not in ('both',phase) and not (out/'cache'/f'dense_phase_{phase}.json').exists():continue
        payload=run_phase(phase,root,out,candidates,ids,samples,valid_ids,torch,faiss,log)
        fs,ss=export_phase(phase,payload,candidates,valid_ids,out,log)
        frames.update(fs);summary.extend(ss);manifests[phase]=payload['manifest'];timings[phase]=payload['timing']
        write_csv(out/'results'/'retrieval_summary_experiment_8_partial.csv',pd.DataFrame(summary))
        gc.collect();torch.cuda.empty_cache()
    result=pd.DataFrame(summary)
    graphs(result,out);paired(frames,out)
    complete=set(manifests)==set(CONFIGS)
    write_json(out/'run_manifest.json',dict(experiment=8,phases=manifests))
    cache_hashes={p.name:sha256(p) for p in sorted((out/'cache').glob('*_top50_multi_gold.jsonl'))}
    write_json(out/'run_completion.json',dict(status='COMPLETE' if complete else 'PARTIAL',num_queries=len(qa),completed_phases=list(manifests),candidate_cache_sha256=cache_hashes,phase_timings=timings,wall_time_sec_this_run=time.perf_counter()-start))
    if complete:
        write_csv(out/'results'/'retrieval_summary_experiment_8.csv',result)
    print(result[result.question_type=='all'][['method','hit@1','recall@10','mrr@10','ndcg@10','complete_evidence@10','recall@50']].to_string(index=False))
    log('EXPERIMENT 8 COMPLETE' if complete else 'EXPERIMENT 8 PARTIAL — run remaining phase.')


if __name__=='__main__':
    main()
