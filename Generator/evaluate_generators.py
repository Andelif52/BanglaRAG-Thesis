"""Bangla RAG generator selection pilot. Python 3.11 standard library only.
Run in Andelif/Generator. Uses local Ollama, frozen multi-gold QA and corpus.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import statistics
import time
import unicodedata
import urllib.request
import urllib.error
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ('gemma4:e4b-it-qat', 'qwen3.5:4b-q4_K_M')
TYPES = ('alternative_evidence', 'complementary_evidence')
MODES = ('no_context', 'gold_evidence')
QA_HASH = '45129c33e316485eb5c4e21aad93acc74e0009af6780c32bab9e1bc56dfbb9b2'
CORPUS_HASH = '6cffb9f20d82b487e53b14ac28f5bfe0ca342d137bcd02f0331af09efbc7c74a'
SEED = 42
OPTIONS = {'temperature': 0, 'seed': SEED, 'num_ctx': 8192, 'num_predict': 256}
SYSTEM = ('আপনি একজন বাংলা প্রশ্নোত্তর সহকারী। প্রশ্নের সরাসরি, সংক্ষিপ্ত ও নির্ভুল উত্তর বাংলায় দিন। '
          'প্রশ্নের সব অংশের উত্তর দিন। প্রাসঙ্গিক তথ্য দেওয়া থাকলে কেবল সেই তথ্যের ভিত্তিতে উত্তর দিন। '
          'উত্তর জানা না থাকলে বা প্রদত্ত তথ্য যথেষ্ট না হলে তা স্পষ্টভাবে জানান। '
          'অপ্রয়োজনীয় ব্যাখ্যা বা চিন্তার ধাপ লিখবেন না।')

def require(ok, msg):
    if not ok: raise ValueError(msg)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def dump(path, obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def csvout(path, rows):
    require(rows, f'No rows: {path}')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(tmp,path)

def choose_evidence(q):
    # Greedy cover: one or more annotated chunks covering all groups, not all alternatives.
    groups=[set(g['chunk_ids']) for g in q['evidence_groups']]
    remaining=set(range(len(groups))); chosen=[]
    while remaining:
        cid=max(q['gold_chunk_ids'],key=lambda x:sum(x in groups[i] for i in remaining))
        covered={i for i in remaining if cid in groups[i]}
        require(covered, f"Uncoverable evidence groups: {q['qa_id']}")
        chosen.append(cid); remaining-=covered
    return chosen

def select(qa):
    require(isinstance(qa,list) and len(qa)==2004,'Expected 2,004 QA records')
    require(len({q['qa_id'] for q in qa})==len(qa),'Duplicate QA IDs')
    require(Counter(q['question_type'] for q in qa)==dict(zip(TYPES,(1020,984))),'Unexpected QA type counts')
    rng=random.Random(SEED); sample=[]
    for typ in TYPES:
        pool=sorted((q for q in qa if q['question_type']==typ),key=lambda q:q['qa_id'])
        for q in rng.sample(pool,10):
            sample.append(dict(q,selected_gold_chunk_ids=choose_evidence(q)))
    return sample

def prepare(root):
    qa_path=root/'qa_pairs_multi_gold.json'; corpus=root/'bnwiki_chunks.jsonl'
    require(sha(qa_path)==QA_HASH,'QA SHA-256 mismatch: use the frozen Experiment 6–10 dataset')
    sample=select(read(qa_path))
    needed={c for q in sample for c in q['selected_gold_chunk_ids']}
    texts={}; h=hashlib.sha256(); n=0
    with corpus.open('rb') as f:
        for line in f:
            h.update(line)
            if not line.strip(): continue
            n+=1; obj=json.loads(line); cid=obj['chunk_id']
            if cid in needed:
                require(cid not in texts,f'Duplicate selected chunk: {cid}')
                require(isinstance(obj['text'],str) and obj['text'].strip(),f'Empty text: {cid}')
                texts[cid]=obj['text']
    require(n==481510 and h.hexdigest()==CORPUS_HASH,'Corpus count/hash mismatch')
    require(set(texts)==needed,'Missing gold passage')
    for q in sample: q['passages']=[{'chunk_id':c,'text':texts[c]} for c in q['selected_gold_chunk_ids']]
    return sample

def messages(q,mode):
    text='প্রশ্ন: '+q['question']
    if mode=='gold_evidence':
        text+='\n\nপ্রাসঙ্গিক তথ্য:\n'+'\n\n'.join(f"[{j}] {p['text']}" for j,p in enumerate(q['passages'],1))
    return [{'role':'system','content':SYSTEM},{'role':'user','content':text+'\n\nউত্তর:'}]

def api(path,payload=None):
    data=None if payload is None else json.dumps(payload,ensure_ascii=False).encode('utf-8')
    req=urllib.request.Request('http://127.0.0.1:11434'+path,data=data,headers={'Content-Type':'application/json'})
    # Do not route local requests via a configured proxy.
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req,timeout=600) as r: obj=json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'Ollama {path}: HTTP {e.code}: {e.read().decode("utf-8",errors="replace")}') from e
    except urllib.error.URLError as e:
        raise RuntimeError('Cannot reach local Ollama. Start Ollama and retry.') from e
    require('error' not in obj, str(obj.get('error')))
    return obj

def tags():
    return {m.get('name',m.get('model')):m for m in api('/api/tags')['models']}

def unload(model):
    api('/api/generate',{'model':model,'keep_alive':0,'stream':False})

def ps(model):
    return next((r for r in api('/api/ps')['models'] if r.get('name',r.get('model'))==model),{})

def chat(model,msgs):
    start=time.perf_counter()
    r=api('/api/chat',{'model':model,'messages':msgs,'stream':False,'think':False,
        'keep_alive':'10m','options':OPTIONS})
    elapsed=time.perf_counter()-start
    require(r.get('done') is True and isinstance(r.get('message',{}).get('content'),str),'Incomplete Ollama reply')
    return r,elapsed

def normalize(text):
    # NFC + Unicode decimal digits + punctuation normalization; retain Bengali combining marks.
    out=[]
    for c in unicodedata.normalize('NFC',text).casefold():
        if c.isdecimal(): out.append(str(unicodedata.decimal(c)))
        elif unicodedata.category(c)[0] in ('P','S'): out.append(' ')
        elif c in ('\u200c','\u200d','\ufeff'): continue
        else: out.append(c)
    return ' '.join(''.join(out).split())

def scores(answer,ref):
    a,b=normalize(answer),normalize(ref); x,y=a.split(),b.split()
    common=sum((Counter(x)&Counter(y)).values())
    return int(a==b),2*common/(len(x)+len(y)) if x and y else 0.0

def record(model,q,mode,r,elapsed,loaded):
    m=r['message']; ans=m['content'].strip(); ref=q['answer']; em,f1=scores(ans,ref)
    n=r.get('eval_count',0) or 0; dur=(r.get('eval_duration',0) or 0)/1e9
    p=r.get('prompt_eval_count',0) or 0; cached=r.get('prompt_eval_cached_count',0) or 0
    # prompt count is diagnostic, not proof of absence of input truncation.
    return {'model':model,'qa_id':q['qa_id'],'question_type':q['question_type'],'condition':mode,
            'question':q['question'],'reference_answer':ref,'generated_answer':ans,
            'gold_chunk_ids':q['selected_gold_chunk_ids'] if mode=='gold_evidence' else [],
            'messages':messages(q,mode),'response':r,'wall_seconds':elapsed,
            'server_seconds':(r.get('total_duration',0) or 0)/1e9,
            'load_seconds':(r.get('load_duration',0) or 0)/1e9,
            'prompt_tokens':p,'cached_prompt_tokens':cached,'output_tokens':n,'tokens_per_second':n/dur if dur else None,
            'done_reason':r.get('done_reason',''),'empty_answer':not ans,
            'thinking_returned':bool(m.get('thinking')),'possible_context_limit':p+cached+n>=OPTIONS['num_ctx']-64,
            'loaded_size_bytes':loaded.get('size'),'loaded_vram_bytes':loaded.get('size_vram'),
            'loaded_context':loaded.get('context_length'),'normalized_em':em,'token_f1':f1}

def export(out,rows):
    flat=[]
    for i,r in enumerate(rows,1):
        f={k:v for k,v in r.items() if k not in ('messages','response','gold_chunk_ids')}
        f['gold_chunk_ids']=json.dumps(r['gold_chunk_ids'],ensure_ascii=False); flat.append(f)
    csvout(out/'generator_answers.csv',flat)
    summaries=[]
    for model in MODELS:
        for mode in MODES:
            for typ in ('all',*TYPES):
                a=[r for r in rows if r['model']==model and r['condition']==mode and (typ=='all' or r['question_type']==typ)]
                if not a: continue
                s={'model':model,'condition':mode,'question_type':typ,'num_answers':len(a)}
                for key in ('normalized_em','token_f1','wall_seconds','server_seconds','load_seconds','prompt_tokens','output_tokens','tokens_per_second','loaded_vram_bytes'):
                    vals=[r[key] for r in a if r[key] is not None]; s['mean_'+key]=statistics.mean(vals) if vals else None
                s.update(median_wall_seconds=statistics.median(r['wall_seconds'] for r in a),
                         empty_answers=sum(r['empty_answer'] for r in a),
                         length_stops=sum(r['done_reason']=='length' for r in a),
                         thinking_returned=sum(r['thinking_returned'] for r in a),
                         possible_context_limit=sum(r['possible_context_limit'] for r in a))
                summaries.append(s)
    csvout(out/'generator_summary.csv',summaries)
    # Blind model identity and condition for initial correctness/fluency review; mapping separate.
    shuffled=list(rows); random.Random(SEED+1).shuffle(shuffled)
    review=[]; mapping=[]
    for i,r in enumerate(shuffled,1):
        rid=f'R{i:03d}'
        review.append({'review_id':rid,'qa_id':r['qa_id'],'question':r['question'],'reference_answer':r['reference_answer'],
                       'generated_answer':r['generated_answer'],'correctness_0_1_2':'','completeness_0_1_2':'','fluency_0_1_2':'','unsupported_or_incorrect_claims':'','notes':''})
        mapping.append({'review_id':rid,'model':r['model'],'condition':r['condition'],'qa_id':r['qa_id']})
    csvout(out/'human_review.csv',review); csvout(out/'review_key.csv',mapping)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=HERE.parent); ap.add_argument('--output',type=Path,default=HERE/'pilot_outputs'); ap.add_argument('--validate-only',action='store_true'); args=ap.parse_args()
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True); cp=out/'checkpoint'; cp.mkdir(exist_ok=True)
    def log(s):
        s=f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {s}'; print(s,flush=True)
        with (out/'generator_pilot_log.txt').open('a',encoding='utf-8') as f:f.write(s+'\n')
    log('Validating frozen dataset and corpus; selecting 10+10 questions (seed 42).')
    sample=prepare(args.root.resolve()); dump(out/'selected_questions.json',sample)
    log(f'Selected {len(sample)} questions, {len({c for q in sample for c in q["selected_gold_chunk_ids"]})} unique evidence chunks.')
    if args.validate_only: return
    available=tags(); require(all(m in available for m in MODELS),'Both exact Ollama model tags must be installed; run ollama list')
    model_info={m:available[m] for m in MODELS}
    manifest={'qa_sha256':QA_HASH,'corpus_sha256':CORPUS_HASH,'sample_sha256':sha(out/'selected_questions.json'),'script_sha256':sha(Path(__file__)),'models':{m:{'digest':model_info[m]['digest'],'details':model_info[m].get('details',{})} for m in MODELS},'ollama':api('/api/version'),'python':platform.python_version(),'options':OPTIONS,'think':False,'system':SYSTEM,'seed':SEED}
    manifest_path=out/'run_manifest.json'
    if manifest_path.exists(): require(read(manifest_path)==manifest,'Manifest changed. Use a new --output folder; do not combine incompatible runs.')
    else: dump(manifest_path,manifest)
    require(not (out/'run_completion.json').exists() or len(list(cp.glob('*.json')))==80,'Completion file/checkpoint count mismatch')
    rows=[]; total=80
    for mi,model in enumerate(MODELS):
        tasks=[(q,mode,cp/f'{mi}_{i:02d}_{mode}.json') for i,q in enumerate(sample) for mode in MODES]
        pending=[x for x in tasks if not x[2].exists()]
        # Validate every existing checkpoint before using it.
        for q,mode,path in tasks:
            if path.exists():
                r=read(path); require(r['model']==model and r['qa_id']==q['qa_id'] and r['condition']==mode and r['messages']==messages(q,mode),'Checkpoint mismatch: '+str(path))
        if pending:
            for other in MODELS:
                if other!=model and ps(other): unload(other)
            require(not [r for r in api('/api/ps')['models'] if r.get('name',r.get('model'))!=model],'Stop other Ollama models before evaluation.')
            log(f'Warming {model}; {len(pending)} answers remaining.')
            chat(model,[{'role':'system','content':SYSTEM},{'role':'user','content':'শুধু একটি শব্দে উত্তর দিন: আকাশের রং কী?'}])
            loaded=ps(model); log(f'Warm model allocation: {json.dumps(loaded,ensure_ascii=False)}')
            require(loaded and loaded.get('context_length')==OPTIONS['num_ctx'],'Requested context not confirmed by Ollama; inspect ollama ps before proceeding.')
            require(loaded.get('size',0)>0 and loaded.get('size_vram',0)>=loaded['size']*.99,'Model is not fully GPU-resident at 8192 context. Stop other GPU apps or choose smaller context in a separate run.')
        for q,mode,path in tasks:
            if path.exists(): r=read(path)
            else:
                response,elapsed=chat(model,messages(q,mode)); loaded=ps(model)
                require(loaded and loaded.get('context_length')==OPTIONS['num_ctx'] and loaded.get('size',0)>0 and loaded.get('size_vram',0)>=loaded['size']*.99,'GPU/context allocation changed during run.')
                r=record(model,q,mode,response,elapsed,loaded); dump(path,r)
            rows.append(r)
            log(f'{len(rows)}/{total} | {model} | {q["qa_id"]} | {mode} | {r["wall_seconds"]:.2f}s | F1={r["token_f1"]:.3f}'+(' | REVIEW: empty/length/thinking/context flag' if r['empty_answer'] or r['done_reason']=='length' or r['thinking_returned'] or r['possible_context_limit'] else ''))
        if ps(model): unload(model)
    require(len(rows)==total,'Missing results'); export(out,rows)
    dump(out/'run_completion.json',{'answers':len(rows),'completed':time.strftime('%Y-%m-%d %H:%M:%S'),'files':{name:sha(out/name) for name in ('generator_answers.csv','generator_summary.csv','human_review.csv','review_key.csv','selected_questions.json','run_manifest.json')}})
    log('PILOT COMPLETE — automatic scores are lexical proxies; human review required.')

if __name__=='__main__': main()
