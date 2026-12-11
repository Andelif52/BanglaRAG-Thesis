#!/usr/bin/env python3
"""Live full-corpus Bangla RAG, using the original thesis artifacts.
Place in Andelif/Generator. No downloads, rebuilding, or changes to experiment files.
V3: retained retrieval configurations only; V2 scoring and memory guards unchanged.
First: --check. Then --verify-baseline or interactive mode.
Use --sequential to disable Qwen co-residency.
"""
import argparse
import ctypes
from functools import lru_cache
from statistics import median
import gc
import hashlib
import json
import math
import pickle
import time
from pathlib import Path
from collections import defaultdict
import urllib.request
import urllib.error
import numpy as np

HERE = Path(__file__).resolve().parent
N = 481510
CORPUS_HASH = '6cffb9f20d82b487e53b14ac28f5bfe0ca342d137bcd02f0331af09efbc7c74a'
BM_HASH = '5dcbdb81ca2d6879363eee2545946dd3c5feca34a56cca21aec2ffc9eeb55c41'
GEN = 'qwen3.5:4b-q4_K_M'
GEN_DIGEST = 'd8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04'
OPTIONS = dict(temperature=0, seed=42, num_ctx=8192, num_predict=256)
SYSTEM = ('আপনি একজন বাংলা প্রশ্নোত্তর সহকারী। প্রশ্নের সরাসরি, সংক্ষিপ্ত ও নির্ভুল উত্তর বাংলায় দিন। '
          'প্রশ্নের সব অংশের উত্তর দিন। প্রাসঙ্গিক তথ্য দেওয়া থাকলে কেবল সেই তথ্যের ভিত্তিতে উত্তর দিন। '
          'উত্তর জানা না থাকলে বা প্রদত্ত তথ্য যথেষ্ট না হলে তা স্পষ্টভাবে জানান। '
          'অপ্রয়োজনীয় ব্যাখ্যা বা চিন্তার ধাপ লিখবেন না।')
ENC = {
    'e5': ('intfloat/multilingual-e5-base','d128750597153bb5987e10b1c3493a34e5a4502a',768,512,'query: ','passage: '),
    'bge': ('BAAI/bge-m3','5617a9f61b028005a4858fdac845db406aefb181',1024,512,'',''),
}
RER = {
    'mm': ('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1','1427fd652930e4ba29e8149678df786c240d8825'),
    'bge': ('BAAI/bge-reranker-v2-m3','953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'),
}
METHODS = {
    'none':'Qwen only', 'bm25':'BM25',
    'mm50':'BM25 Top-50 + mMARCO', 'bge50':'BM25 Top-50 + BGE (raw logits)',
    'e5':'Dense E5', 'bge':'Dense BGE-M3', 'rrfe5':'RRF BM25 + E5',
    'rrfbge':'RRF BM25 + BGE-M3', 'bge100':'BM25 Top-100 + BGE (CrossEncoder)',
    'exp10':'RRF BGE Top-50 + BGE CrossEncoder',
}

def require(ok, msg):
    if not ok: raise RuntimeError(msg)

def log(msg): print(msg, flush=True)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def api(path,payload=None):
    data=None if payload is None else json.dumps(payload,ensure_ascii=False).encode('utf-8')
    request=urllib.request.Request('http://127.0.0.1:11434'+path,data=data,headers={'Content-Type':'application/json'})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request,timeout=600) as f: out=json.load(f)
    except urllib.error.URLError as e: raise RuntimeError(f'Local Ollama {path}: {e}. Ensure Ollama is running.') from e
    require('error' not in out,str(out.get('error')))
    return out

def verify_generator():
    rows=api('/api/tags')['models']
    model=next((x for x in rows if x.get('name',x.get('model'))==GEN),None)
    require(model is not None,f'Missing {GEN}; check ollama list.')
    require(model['digest']==GEN_DIGEST,'Qwen model digest differs from generator pilot. Do not silently substitute.')

def unload_ollama():
    # Only unload the selected thesis generator; other running models are not stopped automatically.
    rows=api('/api/ps')['models']
    other=[r.get('name',r.get('model')) for r in rows if r.get('name',r.get('model'))!=GEN]
    require(not other,f'Other Ollama models loaded: {other}. Stop them manually first.')
    if rows: api('/api/generate',{'model':GEN,'keep_alive':0,'stream':False})
    for _ in range(50):
        if not api('/api/ps')['models']: return
        time.sleep(.1)
    raise RuntimeError('Ollama has not released its model; stop it manually and retry.')

@lru_cache(maxsize=8)
def snapshot(name, revision):
    from huggingface_hub import snapshot_download
    p=Path(snapshot_download(repo_id=name,revision=revision,local_files_only=True))
    require(p.name==revision,f'Wrong snapshot for {name}')
    return p

# Windows available physical RAM. Unknown values fail closed (sequential mode).
def free_ram_bytes():
    try:
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                (x, ctypes.c_ulonglong) for x in ('total_phys','avail_phys','total_page',
                    'avail_page','total_virtual','avail_virtual','avail_extended')]
        status=MemoryStatus(); status.length=ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)): return None
        return int(status.avail_phys)
    except (AttributeError, OSError):
        return None

GIB=1024**3
MIN_FREE_GPU=6*GIB
MIN_FREE_RAM=4*GIB


def dense_paths(root, key):
    require(key in ENC,'Unsupported dense encoder')
    p=root/'Experiment-3'/'outputs'
    return p/'indexes'/f'faiss_index_{key}.index',p/'embeddings'/f'corpus_embeddings_{key}.npy',p/'embeddings'/f'corpus_chunk_ids_{key}.json'

class Corpus:
    def __init__(self,path):
        self.path=path; self.ids=[]; self.offsets=[]; seen=set(); h=hashlib.sha256()
        log('Checking frozen corpus and building passage offsets (no corpus encoding)...')
        with path.open('rb') as f:
            while True:
                off=f.tell(); raw=f.readline()
                if not raw: break
                h.update(raw)
                if not raw.strip(): continue
                obj=json.loads(raw); cid=obj['chunk_id']
                require(isinstance(cid,str) and cid and cid not in seen,'Invalid/duplicate corpus ID')
                seen.add(cid); self.ids.append(cid); self.offsets.append(off)
        require(len(self.ids)==N and h.hexdigest()==CORPUS_HASH,'Frozen corpus count/hash mismatch')
        log(f'Corpus verified: {N:,} chunks.')
    def passages(self,indices):
        rows=[]
        with self.path.open('rb') as f:
            for i in indices:
                i=int(i); require(0<=i<len(self.ids),'Invalid corpus row'); f.seek(self.offsets[i]); obj=json.loads(f.readline())
                require(obj['chunk_id']==self.ids[i] and isinstance(obj['text'],str) and obj['text'].strip(),'Passage alignment/text failure')
                rows.append({k:obj.get(k,'') for k in ('chunk_id','title','doc_id','text','source')})
        return rows

def top(scores,n):
    require(scores.ndim==1 and np.isfinite(scores).all(),'Invalid scores')
    ids=np.argsort(scores)[-n:][::-1]
    return ids.tolist(),scores[ids].astype(float).tolist()

def fuse(a,b,n=50):
    scores=defaultdict(float)
    for ids in (a,b):
        for rank,i in enumerate(ids,1): scores[i]+=1/(60+rank)
    pairs=sorted(scores.items(),key=lambda x:x[1],reverse=True)[:n]
    return [i for i,s in pairs],[s for i,s in pairs]

class Backend:
    def __init__(self,root,sequential=False):
        self.sequential=sequential; self.resource_events=[]
        verify_generator(); self.root=root; self.corpus=Corpus(root/'bnwiki_chunks.jsonl')
        self.bm=None; self.bm_verified=False; self.index=None; self.index_key=None; self.validated=set()
    def clear_cpu(self,keep=None):
        released=False
        if keep!='bm25' and self.bm is not None:
            self.bm=None; released=True
        if keep!=self.index_key and self.index is not None:
            self.index=None; self.index_key=None; released=True
        if released: gc.collect()
    def prepare_neural(self,stage,min_ram=MIN_FREE_RAM):
        # Keep only Qwen + one retrieval model if there is conservative headroom.
        # Never retain multiple neural retrieval models or BM25 + FAISS together.
        rows=api('/api/ps')['models']
        other=[r.get('name',r.get('model')) for r in rows if r.get('name',r.get('model'))!=GEN]
        require(not other,f'Other Ollama models loaded: {other}. Stop them manually first.')
        if not rows:
            self.resource_events.append(dict(stage=stage,action='qwen_not_loaded'))
            return False
        ram=free_ram_bytes(); gpu=None
        if not self.sequential and ram is not None and ram>=min_ram:
            try:
                import torch
                gpu=int(torch.cuda.mem_get_info()[0])
            except (RuntimeError, OSError, AttributeError):
                pass
        model=rows[0]
        fully_gpu=bool(model.get('size')) and model.get('size_vram')==model.get('size')
        keep=(not self.sequential and fully_gpu and ram is not None and ram>=min_ram
              and gpu is not None and gpu>=MIN_FREE_GPU)
        event=dict(stage=stage,action='keep_qwen' if keep else 'unload_qwen',
                   free_ram_bytes=ram,free_gpu_bytes=gpu,minimum_ram_bytes=min_ram,
                   minimum_gpu_bytes=MIN_FREE_GPU)
        self.resource_events.append(event)
        log(f'{stage}: '+('keeping Qwen resident (guard passed)' if keep else 'using sequential loading'))
        if not keep: unload_ollama()
        return keep
    def bm_scores(self,q):
        self.clear_cpu('bm25')
        if self.bm is None:
            p=self.root/'Experiment-1'/'outputs'/'indexes'/'bm25.pkl'
            if not self.bm_verified:
                require(sha(p)==BM_HASH,'BM25 index differs from validated Experiment 6 pickle'); self.bm_verified=True
            log('Loading original BM25 index into RAM...')
            with p.open('rb') as f: self.bm=pickle.load(f) # trusted local, hash-pinned artifact only
            require(self.bm.corpus_size==N,'BM25 size mismatch')
        s=np.asarray(self.bm.get_scores(q.split())); require(s.shape==(N,),'BM25 score shape mismatch'); return s
    def dense(self,q,key):
        require(key in ENC,'Unsupported dense encoder')
        import torch,faiss
        from sentence_transformers import SentenceTransformer
        require(torch.cuda.is_available(),'CUDA unavailable; use thesis venv.')
        self.clear_cpu(key)
        kept=self.prepare_neural('dense:'+key, min_ram=6*GIB if self.index is None else MIN_FREE_RAM)
        name,rev,dim,maxlen,qp,pp=ENC[key]; ip,ep,mp=dense_paths(self.root,key)
        if self.index is None:
            log(f'Loading saved {key} CPU FAISS index...'); self.index=faiss.read_index(str(ip)); self.index_key=key
        index=self.index
        require(isinstance(index,faiss.IndexFlatIP) and index.ntotal==N and index.d==dim,'FAISS index type/shape mismatch')
        saved=np.load(ep,mmap_mode='r',allow_pickle=False)
        require(saved.shape==(N,dim) and saved.dtype==np.float32,'Embedding shape/dtype mismatch')
        probes=np.linspace(0,N-1,16,dtype=int).tolist()
        if key not in self.validated:
            require(json.loads(mp.read_text(encoding='utf-8-sig'))==self.corpus.ids,'Dense chunk ID/order mismatch')
            for i in range(0,N,8192):
                v=saved[i:i+8192]
                require(np.isfinite(v).all() and np.array_equal(index.reconstruct_n(i,len(v)),v),f'FAISS vector mismatch at {i}')
                require(np.all(np.abs(np.linalg.norm(v,axis=1)-1)<.001),'Non-unit embeddings')
        if kept: self.prepare_neural('dense:'+key+':after_index')
        log(f'Loading {name} (local pinned revision)...')
        model=SentenceTransformer(str(snapshot(name,rev)),device='cuda',local_files_only=True)
        model.max_seq_length=maxlen; model.eval()
        require(next(model.parameters()).dtype==torch.float32,'Expected original FP32 encoder')
        def encode(texts):
            x=model.encode(texts,batch_size=16,show_progress_bar=False,convert_to_numpy=True,normalize_embeddings=False)
            x=np.ascontiguousarray(x,dtype=np.float32)
            require(x.shape==(len(texts),dim) and np.isfinite(x).all() and np.all(np.linalg.norm(x,axis=1)>0),'Invalid embeddings')
            faiss.normalize_L2(x)
            return x
        try:
            if key not in self.validated:
                texts=[p['text'] for p in self.corpus.passages(probes)]
                x=encode([pp+t.replace('\n',' ').strip() for t in texts]); y=np.asarray(saved[probes])
                cosine=(x*y).sum(axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
                require(float(cosine.min())>=.999,'Encoder compatibility probe failed; do not rebuild automatically')
                self.validated.add(key); log(f'{key} index and model probe checks passed.')
            vec=encode([qp+q.replace('\n',' ').strip()])
            scores,ids=index.search(vec,50); require(np.isfinite(scores).all() and np.all(ids>=0),'Invalid dense results')
            return ids[0].tolist(),scores[0].astype(float).tolist()
        finally:
            del model,saved; gc.collect(); torch.cuda.empty_cache()
    def rerank(self,q,ids,key,raw):
        import torch
        require(torch.cuda.is_available(),'CUDA unavailable')
        self.clear_cpu(); self.prepare_neural('rerank:'+key)
        name,rev=RER[key]; path=snapshot(name,rev)
        pairs=[[q,p['text']] for p in self.corpus.passages(ids)]
        log(f'Loading {name}; reranking {len(ids)} candidates...')
        if raw:
            from transformers import AutoTokenizer,AutoModelForSequenceClassification
            tok=AutoTokenizer.from_pretrained(str(path),trust_remote_code=True,local_files_only=True)
            model=AutoModelForSequenceClassification.from_pretrained(str(path),trust_remote_code=True,local_files_only=True,torch_dtype=torch.float32).to('cuda').eval()
            try:
                vals=[]
                with torch.no_grad():
                    for i in range(0,len(pairs),16):
                        batch=pairs[i:i+16]
                        x=tok([p[0] for p in batch],[p[1] for p in batch],padding=True,truncation=True,max_length=512,return_tensors='pt')
                        z=model(**{k:v.to('cuda') for k,v in x.items()}).logits
                        require(z.ndim==2 and z.shape[0]==len(batch),'Invalid logits')
                        vals.extend((z.squeeze(-1) if z.shape[-1]==1 else z[:,-1]).cpu().float().numpy().tolist())
                scores=np.asarray(vals,dtype=np.float32)
            finally: del model,tok; gc.collect(); torch.cuda.empty_cache()
        else:
            from sentence_transformers import CrossEncoder
            model=CrossEncoder(str(path),device='cuda',max_length=512); model.model.eval()
            require(next(model.model.parameters()).dtype==torch.float32,'Expected original FP32 reranker')
            try: scores=np.asarray(model.predict(pairs,batch_size=16,show_progress_bar=False)).reshape(-1)
            finally: del model; gc.collect(); torch.cuda.empty_cache()
        require(scores.shape==(len(ids),) and np.isfinite(scores).all(),'Invalid reranker scores')
        order=np.argsort(scores)[::-1]; return [ids[int(i)] for i in order],scores[order].astype(float).tolist()
    def retrieve(self,q,method):
        if method=='none': return [],[]
        if method=='bm25': return top(self.bm_scores(q),200)
        if method in ENC: return self.dense(q,method)
        if method in ('mm50','bge50','bge100'):
            ids,_=top(self.bm_scores(q),200); return self.rerank(q,ids[:100 if method=='bge100' else 50],'mm' if method=='mm50' else 'bge',method!='bge100')
        if method in ('rrfe5','rrfbge','exp10'):
            bm,_=top(self.bm_scores(q),200); dense,_=self.dense(q,'e5' if method=='rrfe5' else 'bge'); ids,scores=fuse(bm[:50],dense)
            return self.rerank(q,ids,'bge',False) if method=='exp10' else (ids,scores)
        raise ValueError(method)
    def answer(self,q,method,k=3):
        require(method in METHODS and q.strip() and 1<=k<=5,'Invalid method/question/context count')
        self.resource_events=[]
        t=time.perf_counter(); ids,scores=self.retrieve(q,method)
        require(len(ids)==len(scores) and len(set(ids))==len(ids) and all(math.isfinite(s) for s in scores),'Invalid final ranking')
        passages=self.corpus.passages(ids[:k]); retrieval=time.perf_counter()-t if method!='none' else 0.0
        for p,s in zip(passages,scores): p['score']=s
        text='প্রশ্ন: '+q
        if passages: text+='\n\nপ্রাসঙ্গিক তথ্য:\n'+'\n\n'.join(f'[{i}] {p["text"]}' for i,p in enumerate(passages,1))
        messages=[dict(role='system',content=SYSTEM),dict(role='user',content=text+'\n\nউত্তর:')]
        # Pilot settings retained. Actual tokenizer budget is not available here;
        # limit the demo to at most five passages, flag possible context truncation.
        t=time.perf_counter(); r=api('/api/chat',dict(model=GEN,messages=messages,stream=False,think=False,keep_alive='10m',options=OPTIONS)); gen=time.perf_counter()-t
        require(r.get('done') is True and isinstance(r.get('message',{}).get('content'),str),'Incomplete Ollama response')
        p=r.get('prompt_eval_count',0) or 0; cache=r.get('prompt_eval_cached_count',0) or 0; n=r.get('eval_count',0) or 0
        flags=[]
        if not r['message']['content'].strip(): flags.append('empty answer')
        if r.get('done_reason')=='length': flags.append('output token limit')
        if r['message'].get('thinking'): flags.append('thinking returned')
        if p+cache+n>=OPTIONS['num_ctx']-64: flags.append('possible context limit; retry with fewer passages')
        loaded=next((x for x in api('/api/ps')['models'] if x.get('name',x.get('model'))==GEN),{})
        return dict(question=q,method=method,generator=GEN,answer=r['message']['content'],passages=passages,
                    retrieval_seconds=retrieval,generation_seconds=gen,wall_seconds=retrieval+gen,
                    prompt_tokens=p,cached_prompt_tokens=cache,output_tokens=n,done_reason=r.get('done_reason'),flags=flags,
                    generator_loaded_size_bytes=loaded.get('size'),generator_vram_bytes=loaded.get('size_vram'),
                    backend_version='v3',sequential=self.sequential,resource_events=list(self.resource_events),
                    ranked_chunk_ids=[self.corpus.ids[int(i)] for i in ids],ranked_scores=scores,
                    timing_scope='live; includes applicable resource loading; excludes initial corpus verification and result display')

def check(root):
    paths=[root/'bnwiki_chunks.jsonl',root/'Experiment-1'/'outputs'/'indexes'/'bm25.pkl']
    for key in ENC: paths.extend(dense_paths(root,key))
    errors=[]
    for p in paths:
        if p.is_file(): log(f'OK  {p.relative_to(root)} ({p.stat().st_size/1024**2:.1f} MiB)')
        else: errors.append(f'Missing: {p}')
    try:
        import torch,faiss,rank_bm25,sentence_transformers
        require(torch.cuda.is_available(),'CUDA unavailable'); log(f'GPU: {torch.cuda.get_device_name(0)}')
    except Exception as e: errors.append(str(e))
    for name,rev,*_ in (*ENC.values(),*RER.values()):
        try: snapshot(name,rev); log(f'OK  {name} @ {rev}')
        except Exception as e: errors.append(f'{name}: {e}')
    try: verify_generator(); log(f'OK  Qwen pilot model digest; Ollama {api("/api/version")}')
    except Exception as e: errors.append(str(e))
    if errors:
        for e in errors: log('FAIL '+e)
        raise SystemExit(1)
    log('PRECHECK PASSED (file presence and model availability only; content validation occurs on use).')

def display(r):
    log('\nANSWER:\n'+r['answer'])
    log(f'\nRetrieval: {r["retrieval_seconds"]:.2f}s | Generation: {r["generation_seconds"]:.2f}s')
    log(f'Prompt tokens reported: {r["prompt_tokens"]} | Output tokens: {r["output_tokens"]}')
    for i,p in enumerate(r['passages'],1): log(f'[{i}] {p["chunk_id"]} | {p["title"]} | {p["score"]:.6f}')
    for f in r['flags']: log('WARNING: '+f)

def load_baseline(path):
    cases={}; skipped=0
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip(): continue
            r=json.loads(line); key=(r['method'],r['question'])
            if r['method'] not in METHODS:
                skipped+=1; continue
            require(r['generator']==GEN,'Unexpected baseline generator')
            require(len(r['passages'])==(0 if r['method']=='none' else 3),'Baseline must use top-k=3')
            if key in cases:
                old=cases[key][0]
                require([p['chunk_id'] for p in old['passages']]==[p['chunk_id'] for p in r['passages']],
                        f'Inconsistent baseline rankings: {key}')
            cases.setdefault(key,[]).append(r)
    require(set(m for m,q in cases)==set(METHODS),f'Baseline must include all {len(METHODS)} supported configurations')
    if skipped: log(f'Skipped {skipped} records outside the current configuration set.')
    return cases

def compare_case(r,old_rows):
    old=old_rows[0]
    a=[p['chunk_id'] for p in old['passages']]; b=[p['chunk_id'] for p in r['passages']]
    rank_ok=a==b
    score_ok=rank_ok and bool(np.allclose([p['score'] for p in old['passages']],
                                  [p['score'] for p in r['passages']],rtol=1e-5,atol=1e-6))
    size=r.get('generator_loaded_size_bytes')
    return dict(method=r['method'],question=r['question'],baseline_top_ids=a,v3_top_ids=b,
                top3_match=rank_ok,top3_scores_close=score_ok,
                answer_identical=r['answer']==old['answer'],flags=r['flags'],
                qwen_fully_gpu=bool(size) and size==r.get('generator_vram_bytes'),
                baseline_runs=len(old_rows),baseline_median_wall_seconds=median(x['wall_seconds'] for x in old_rows),
                v3_wall_seconds=r['wall_seconds'],v3_retrieval_seconds=r['retrieval_seconds'],
                v3_generation_seconds=r['generation_seconds'],resource_events=r['resource_events'])

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',type=Path,default=HERE.parent)
    parser.add_argument('--check',action='store_true'); parser.add_argument('--method',choices=METHODS); parser.add_argument('--question'); parser.add_argument('--top-k',type=int,choices=range(1,6),default=3)
    parser.add_argument('--sequential',action='store_true',help='Use original sequential GPU loading policy')
    parser.add_argument('--verify-baseline',nargs='?',type=Path,const=HERE/'live_rag_outputs'/'live_queries.jsonl',help='Replay saved unique question/method pairs; compare only recorded top-3')
    args=parser.parse_args(); root=args.root.resolve()
    if args.check: check(root); return
    require(bool(args.method)==bool(args.question),'Supply both --method and --question, or neither for interactive mode')
    require(not args.verify_baseline or (not args.method and args.top_k==3),'Baseline mode requires top-k=3 and no explicit method/question')
    cases=load_baseline(args.verify_baseline) if args.verify_baseline else None
    backend=Backend(root,sequential=args.sequential); out=HERE/'live_rag_outputs_v3'; out.mkdir(exist_ok=True)
    def run(method,q,k):
        r=backend.answer(q,method,k)
        with (out/'live_queries_v3.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
        display(r); return r
    if cases is not None:
        results=[]; report=out/'baseline_comparison.json'
        def save(complete):
            report.write_text(json.dumps(dict(complete=complete,expected_cases=len(cases),completed_cases=len(results),
                baseline=str(args.verify_baseline.resolve()),sequential=args.sequential,
                scope='Top-3 IDs and scores only; no historical full rankings available. Latencies are descriptive, not a controlled benchmark.',
                cases=results),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        save(False)
        for i,((method,q),rows) in enumerate(cases.items(),1):
            log(f'\nBaseline check {i}/{len(cases)}: {method} | {q}')
            try: result=compare_case(run(method,q,3),rows)
            except Exception as e:
                result=dict(method=method,question=q,error=f'{type(e).__name__}: {e}')
                results.append(result); save(False); log('ERROR: '+result['error']); raise SystemExit(1)
            results.append(result); save(False)
            log(f'Top-3 IDs match: {result["top3_match"]}; scores close: {result["top3_scores_close"]}; Qwen fully GPU: {result["qwen_fully_gpu"]}')
        save(True)
        n=sum(r['top3_match'] and r['top3_scores_close'] for r in results)
        ok=all(r['qwen_fully_gpu'] and not r['flags'] for r in results)
        log(f'CHECK COMPLETE: {n}/{len(results)} top-3 comparisons passed; all GPU/flag checks passed: {ok}. Report: {report}')
        if n!=len(results) or not ok: raise SystemExit(1)
        return
    if args.method: run(args.method,args.question,args.top_k); return
    while True:
        log('\n'+'\n'.join(f'{k:8} {v}' for k,v in METHODS.items()))
        method=input('\nRetriever (type key, or exit): ').strip().lower()
        if method in ('exit','quit'): break
        if method not in METHODS: log('Unknown retriever.'); continue
        q=input('Question: ').strip()
        if not q: continue
        try: run(method,q,args.top_k)
        except Exception as e: log(f'ERROR: {type(e).__name__}: {e}. If memory-related, exit and restart with --sequential.')

if __name__=='__main__': main()
