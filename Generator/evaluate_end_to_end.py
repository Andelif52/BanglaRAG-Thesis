"""Experiment 11: fixed-generator offline end-to-end evaluation on frozen rankings.
Requires existing evaluate_generators.py beside this file; standard library only.
No retrieval inference, training, index rebuilding, or answer caching across cases.
"""
import argparse, csv, hashlib, json, platform, random, statistics, time
from collections import Counter
from pathlib import Path
import evaluate_generators as pilot

HERE = Path(__file__).resolve().parent
GEN = 'qwen3.5:4b-q4_K_M'
DIGEST = 'd8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04'
SEED = 20261211
K = 3
# Physical experiment folders, not pre-defence report numbering.
SOURCES = {
    'bm25': (6, 'experiment_6', 'BM25', 200),
    'mm50': (7, 'BM25_Top50_plus_mMARCO_MiniLM', 'BM25_Top50_plus_mMARCO_MiniLM', 50),
    'bge50': (7, 'BM25_Top50_plus_BGE_M3', 'BM25_Top50_plus_BGE_M3', 50),
    'e5': (8, 'Dense_multilingual_E5_base', 'Dense_multilingual_E5_base', 50),
    'bge': (8, 'Dense_BGE_M3', 'Dense_BGE_M3', 50),
    'rrfe5': (8, 'Hybrid_RRF_BM25_E5_base', 'Hybrid_RRF_BM25_E5_base', 50),
    'rrfbge': (8, 'Hybrid_RRF_BM25_BGE_M3', 'Hybrid_RRF_BM25_BGE_M3', 50),
    'bge100': (9, 'BM25_Top100_plus_BGE_M3', 'BM25_Top100_plus_BGE_M3', 100),
    'exp10': (10, 'experiment_10', 'Hybrid_RRF_BM25_BGE_M3_Top50_plus_BGE_Reranker', 50),
}
CONDITIONS = ('none', *SOURCES, 'gold')
# Exact byte hashes of the historical CSVs inspected before script creation.
RANK_HASHES = {'bm25': '40c4e17f5a64a7d5fcad1ccd4064c5178a2ee2b95b65edf0148a6017bd0901e0', 'mm50': '5c12ffdd7b50ca82fcc91f3242c22935eeb06a6f45e02bc64c37c1b7cec6ce4c', 'bge50': '1f8cc52be67ad41e2f86b00f6e3994a7564914878f8720a5d456a347906dd2c7', 'e5': 'dd8dfe0033b1315e6ee898ef9fa93daf822c8d61dbd99a7366e84fd993398114', 'bge': 'da2f7e77e7ec55a4042ad8d40339ee3c0ce7dd3e3c9c987bb43647a6939243b6', 'rrfe5': '2fb87e0ec4d96685b6a9c4c5bdc0d4342767233904d74d57e4b0f701a326a080', 'rrfbge': '6282fe4e6b37e1d4324235de51633c4ff6548854cc612a4419c194596ead371f', 'bge100': 'c9166697c2ccd7694b379d7a87ef037865986c014d004edda9694f3800286a1c', 'exp10': '5935d00885d61c71a4e3c826cd7b29c0f61fc3ec4438264cb1c006e05da82daa'}
require, sha, read, dump, csvout = pilot.require, pilot.sha, pilot.read, pilot.dump, pilot.csvout

def select(qa, old, n):
    require(len(qa)==2004 and len({q['qa_id'] for q in qa})==2004, 'QA count/ID mismatch')
    require(Counter(q['question_type'] for q in qa)==dict(zip(pilot.TYPES,(1020,984))), 'QA type mismatch')
    byid={q['qa_id']:q for q in qa}
    require(len(old)==20 and len({q['qa_id'] for q in old})==20, 'Expected original 20 pilot QA records')
    for q in old:
        require(q['qa_id'] in byid and all(q[k]==byid[q['qa_id']][k] for k in ('question','answer','question_type','gold_chunk_ids','evidence_groups')), 'Pilot dataset mismatch')
    require({q['qa_id'] for q in old}=={q['qa_id'] for q in pilot.select(qa)}, 'Pilot sample differs from original selection')
    excluded={q['qa_id'] for q in old}; rng=random.Random(SEED); sample=[]
    for typ in pilot.TYPES:
        pool=sorted((q for q in qa if q['question_type']==typ and q['qa_id'] not in excluded),key=lambda q:q['qa_id'])
        sample.extend(rng.sample(pool,n))
    rng.shuffle(sample)
    return sample

def rankings(path, qa, method, depth, selected):
    byid={q['qa_id']:q for q in qa}; seen=set(); result={}
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            qid=r['qa_id']; require(qid in byid and qid not in seen, f'{path}: invalid/duplicate {qid}')
            seen.add(qid); q=byid[qid]
            require(r['method']==method and all(r[k]==q[k] for k in ('question','answer','question_type')), f'{path}: metadata mismatch {qid}')
            require(json.loads(r['gold_chunk_ids'])==q['gold_chunk_ids'] and json.loads(r['evidence_groups'])==q['evidence_groups'],f'{path}: evidence mismatch {qid}')
            ids=json.loads(r['retrieved_chunk_ids']); require(len(ids)==depth and len(set(ids))==depth and all(isinstance(x,str) for x in ids),f'{path}: ranking invalid {qid}')
            if qid in selected: result[qid]=ids[:K]
    require(seen==set(byid) and set(result)==selected, f'{path}: missing QA rows')
    return result

def prepare(root, pilot_file, n, log):
    qp=root/'qa_pairs_multi_gold.json'; cp=root/'bnwiki_chunks.jsonl'
    require(sha(qp)==pilot.QA_HASH,'Frozen QA hash mismatch')
    qa=read(qp); sample=select(qa,read(pilot_file),n); selected={q['qa_id'] for q in sample}
    log(f'Selected {len(sample)} questions, excluding all 20 pilot questions')
    ranks={}; hashes={}
    for name,(exp,suffix,method,depth) in SOURCES.items():
        p=root/f'Experiment-{exp}'/'outputs'/'results'/f'detailed_query_results_{suffix}.csv'
        h=sha(p); require(h==RANK_HASHES[name],f'Historical ranking file hash mismatch: {p}')
        hashes[name]=h; ranks[name]=rankings(p,qa,method,depth,selected); log(f'Validated {name}: 2,004 rows')
    for q in sample:
        q['contexts']={'none':[], **{m:r[q['qa_id']] for m,r in ranks.items()}, 'gold':pilot.choose_evidence(q)}
        require(len(q['contexts']['gold'])<=K,'Gold group cover exceeds context passage cap')
    needed={cid for q in sample for ids in q['contexts'].values() for cid in ids}; passages={}; h=hashlib.sha256(); count=0
    with cp.open('rb') as f:
        for line in f:
            h.update(line)
            if not line.strip(): continue
            count+=1; r=json.loads(line); cid=r['chunk_id']
            if cid in needed:
                require(cid not in passages and isinstance(r['text'],str) and r['text'].strip(),f'Bad corpus chunk {cid}')
                passages[cid]=r['text']
    require(count==481510 and h.hexdigest()==pilot.CORPUS_HASH,'Frozen corpus mismatch')
    require(set(passages)==needed,'Missing selected passage')
    log(f'Verified corpus; extracted {len(passages)} unique passages')
    return sample,passages,hashes

def messages(q, condition, passages):
    # Exactly the pilot's system prompt and context template, never inject reference answer.
    ids=q['contexts'][condition]
    x=dict(q,passages=[{'chunk_id':c,'text':passages[c]} for c in ids])
    return pilot.messages(x,'gold_evidence' if ids else 'no_context')

def coverage(q,condition):
    ids=set(q['contexts'][condition]); groups=q['evidence_groups']; hits=sum(bool(ids.intersection(g['chunk_ids'])) for g in groups)
    return hits/len(groups),int(hits==len(groups))

def allocation():
    p=pilot.ps(GEN); require(p and p.get('context_length')==pilot.OPTIONS['num_ctx'] and p.get('size',0)>0 and p.get('size_vram',0)>=p['size']*.99,'Qwen GPU/context allocation changed; stop other apps and resume')
    return p

def record(q,c,msg,r,t,p):
    ans=r['message']['content'].strip(); em,f1=pilot.scores(ans,q['answer']); cov,complete=coverage(q,c)
    prompt=r.get('prompt_eval_count',0) or 0; out=r.get('eval_count',0) or 0; cache=r.get('prompt_eval_cached_count',0) or 0
    # Prompt token counter semantics may vary; no independent exact tokenizer check.
    return dict(qa_id=q['qa_id'],question_type=q['question_type'],condition=c,question=q['question'],reference_answer=q['answer'],generated_answer=ans,context_chunk_ids=q['contexts'][c],evidence_coverage=cov,complete_evidence=complete,normalized_em=em,token_f1=f1,generation_wall_seconds=t,prompt_tokens=prompt,cached_prompt_tokens=cache,output_tokens=out,done_reason=r.get('done_reason',''),empty_answer=not ans,thinking_returned=bool(r['message'].get('thinking')),possible_context_limit=max(prompt,cache)>=pilot.OPTIONS['num_ctx']-pilot.OPTIONS['num_predict']-64 or max(prompt,cache)+out>=pilot.OPTIONS['num_ctx']-64,loaded_size_bytes=p['size'],loaded_vram_bytes=p['size_vram'],messages=msg,response=r)

def export(out,rows,sample,passages):
    flat=[dict({k:v for k,v in r.items() if k not in ('messages','response','context_chunk_ids')},context_chunk_ids=json.dumps(r['context_chunk_ids'],ensure_ascii=False)) for r in rows]
    csvout(out/'generation_answers.csv',flat)
    summary=[]
    for c in CONDITIONS:
        for typ in ('all',*pilot.TYPES):
            a=[r for r in rows if r['condition']==c and (typ=='all' or r['question_type']==typ)]
            s=dict(condition=c,question_type=typ,num_answers=len(a))
            for key in ('normalized_em','token_f1','evidence_coverage','complete_evidence','generation_wall_seconds'):
                s['mean_'+key]=statistics.mean(r[key] for r in a)
            s.update(median_generation_wall_seconds=statistics.median(r['generation_wall_seconds'] for r in a),empty_answers=sum(r['empty_answer'] for r in a),length_stops=sum(r['done_reason']=='length' for r in a),thinking_returned=sum(r['thinking_returned'] for r in a),possible_context_limit=sum(r['possible_context_limit'] for r in a))
            summary.append(s)
    csvout(out/'generation_summary.csv',summary)
    # Fixed review subset selected independently of scores, same questions across conditions.
    rng=random.Random(SEED+1); ids=set()
    for typ in pilot.TYPES:
        pool=sorted(q['qa_id'] for q in sample if q['question_type']==typ)
        ids.update(rng.sample(pool,min(10,len(pool))))
    review=[r for r in rows if r['qa_id'] in ids]; rng.shuffle(review)
    blind=[]; grounded=[]; key=[]
    for i,r in enumerate(review,1):
        rid=f'G{i:04d}'; common=dict(review_id=rid,qa_id=r['qa_id'],question=r['question'],reference_answer=r['reference_answer'],generated_answer=r['generated_answer'])
        blind.append(dict(common,correctness_0_1_2='',completeness_0_1_2='',fluency_0_1_2='',notes=''))
        if r['context_chunk_ids']:
            grounded.append(dict(common,supplied_evidence='\n\n'.join(f'[{j}] {passages[c]}' for j,c in enumerate(r['context_chunk_ids'],1)),faithfulness_0_1_2='',notes=''))
        key.append(dict(review_id=rid,qa_id=r['qa_id'],condition=r['condition']))
    csvout(out/'human_review.csv',blind); csvout(out/'faithfulness_review.csv',grounded); csvout(out/'review_key.csv',key)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=HERE.parent); ap.add_argument('--output',type=Path,default=HERE/'end_to_end_outputs'); ap.add_argument('--pilot-sample',type=Path,default=HERE/'pilot_outputs'/'selected_questions.json'); ap.add_argument('--per-type',type=int,default=50); ap.add_argument('--validate-only',action='store_true'); args=ap.parse_args()
    require(1<=args.per_type<=974,'Invalid per-type count'); out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True); cp=out/'checkpoint'; cp.mkdir(exist_ok=True)
    def log(s):
        s=f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {s}'; print(s,flush=True)
        with (out/'evaluation_log.txt').open('a',encoding='utf-8') as f:f.write(s+'\n')
    sample,passages,hashes=prepare(args.root.resolve(),args.pilot_sample.resolve(),args.per_type,log)
    tasks=[(q,c) for q in sample for c in CONDITIONS]; rng=random.Random(SEED+2); rng.shuffle(tasks)
    plan=dict(sample=sample,passages=passages,task_order=[[q['qa_id'],c] for q,c in tasks]); plan_path=out/'evaluation_plan.json'
    if plan_path.exists(): require(read(plan_path)==plan,'Evaluation plan changed; choose new output folder')
    else: dump(plan_path,plan)
    log(f'Input validation passed: {len(tasks)} generation requests; top-{K} context cap')
    if args.validate_only: return
    tags=pilot.tags(); require(GEN in tags and tags[GEN]['digest']==DIGEST,'Exact selected Qwen model digest mismatch')
    manifest=dict(script_sha256=sha(Path(__file__)),pilot_script_sha256=sha(Path(pilot.__file__)),qa_sha256=pilot.QA_HASH,corpus_sha256=pilot.CORPUS_HASH,ranking_hashes=hashes,plan_sha256=sha(plan_path),generator=GEN,digest=DIGEST,ollama=pilot.api('/api/version'),python=platform.python_version(),seed=SEED,options=pilot.OPTIONS,system=pilot.SYSTEM,think=False,top_k=K)
    mp=out/'run_manifest.json'
    if mp.exists(): require(read(mp)==manifest,'Manifest mismatch; use separate output directory')
    else: dump(mp,manifest)
    require(not [r for r in pilot.api('/api/ps')['models'] if r.get('name',r.get('model'))!=GEN],'Unload other Ollama models')
    expected={f'{q["qa_id"]}__{c}.json' for q,c in tasks}; require({p.name for p in cp.glob('*.json')}<=expected,'Unexpected checkpoints')
    if (out/'run_completion.json').exists():
        require(len(list(cp.glob('*.json')))==len(tasks) and read(out/'run_completion.json').get('complete') is True,'Completion/checkpoint mismatch')
        log('Already completed; preserving existing exports and review sheets.'); return
    rows=[]; start=time.perf_counter(); new=0
    if len(list(cp.glob('*.json')))<len(tasks):
        pilot.chat(GEN,[{'role':'system','content':pilot.SYSTEM},{'role':'user','content':'শুধু একটি শব্দে উত্তর দিন: আকাশের রং কী?'}]); allocation()
    for i,(q,c) in enumerate(tasks,1):
        p=cp/f'{q["qa_id"]}__{c}.json'; msg=messages(q,c,passages)
        if p.exists():
            r=read(p); require(r['qa_id']==q['qa_id'] and r['condition']==c and r['messages']==msg and r['reference_answer']==q['answer'] and r['context_chunk_ids']==q['contexts'][c],f'Checkpoint mismatch {p}')
        else:
            response,t=pilot.chat(GEN,msg); alloc=allocation(); r=record(q,c,msg,response,t,alloc); dump(p,r); new+=1
        rows.append(r)
        if i%10==0 or i==len(tasks): log(f'{i}/{len(tasks)} complete; new requests {new}; session elapsed {time.perf_counter()-start:.1f}s')
    require(len(rows)==len(tasks),'Incomplete run'); export(out,rows,sample,passages)
    dump(out/'run_completion.json',dict(complete=True,expected=len(tasks),completed=len(rows),empty_answers=sum(r['empty_answer'] for r in rows),length_stops=sum(r['done_reason']=='length' for r in rows),possible_context_limit=sum(r['possible_context_limit'] for r in rows),scope='Frozen retrieval rankings, fresh generation; no online retrieval latency measured'))
    log('EXPERIMENT 11 COMPLETE')

if __name__=='__main__': main()
