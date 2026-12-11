"""Reproduce consolidated thesis figures from archived CSVs and transcribed report tables.
Usage: python create_final_thesis_graphs.py --input-dir PATH --output-dir PATH
Requires pandas, numpy, matplotlib. Does not run models or modify experiment files.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ap=argparse.ArgumentParser(); ap.add_argument('--input-dir',type=Path,default=Path(__file__).resolve().parent); ap.add_argument('--output-dir',type=Path,default=Path('final_thesis_graphs')); args=ap.parse_args()
root=args.input_dir; out=args.output_dir; out.mkdir(parents=True,exist_ok=True); data=out/'chart_data'; data.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':17,'axes.titleweight':'bold','axes.labelsize':12,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9a9a9a','axes.axisbelow':True,'legend.fontsize':10,'figure.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none'})
keys=['bm25','mm50','bge50','e5','bge','rrfe5','rrfbge','bge100','exp10']
gkeys=['none']+keys+['gold']
labels={'none':'Qwen only','bm25':'BM25','mm50':'BM25-50 + mMARCO','bge50':'BM25-50 + BGE rerank','e5':'Dense E5','bge':'Dense BGE-M3','rrfe5':'RRF BM25 + E5','rrfbge':'RRF BM25 + BGE-M3','bge100':'BM25-100 + BGE rerank','exp10':'RRF + BGE rerank','gold':'Gold evidence'}
# Color and marker distinguish the same method in each line plot.
colors=dict(zip(gkeys,['#9c9c9c','#4b5563','#7570b3','#d95f02','#56B4E9','#0072B2','#CC79A7','#009E73','#b8860b','#1e5846','#8291a7']))
markers=['o','s','^','v','D','P','X','h','*']; styles=['-','--','-.',':','--','-.',':','--','-']
def load(f): return pd.read_csv(root/f)
def row(df,method,typ=None):
    s=df[df.method.eq(method)]; s=s if typ is None else s[s.question_type.eq(typ)]; assert len(s)==1,(method,typ,len(s)); return s.iloc[0]
# Values transcribed from pre-defence report 4940_Report.pdf, Tables 4.3, 4.4, 4.5, 4.6.
# Use only K reported for every retained method. Reported values are rounded to four decimals.
ks=[1,5,10,50]; metriccols=[f'recall@{k}' for k in ks]+['mrr@10','ndcg@10']
transcribed={
'mm50':([.3991,.6219,.6801,.7701,.4963,.5410],'Table 4.3, printed p.34'),
'bge50':([.5089,.7036,.7287,.7701,.5920,.6259],'Table 4.3, printed p.34'),
'e5':([.2816,.5462,.6505,.8043,.3993,.4595],'Table 4.6, printed p.39'),
'bge':([.3168,.5922,.6898,.8462,.4332,.4947],'Table 4.6, printed p.39'),
'rrfe5':([.3914,.6597,.7680,.8922,.5076,.5698],'Table 4.6, printed p.39'),
'rrfbge':([.3914,.6806,.7808,.9142,.5157,.5794],'Table 4.6, printed p.39'),
'bge100':([.5233,.7353,.7655,.8074,.6135,.6511],'Table 4.5, printed p.37')}
single=[]
for k in keys:
    if k=='bm25':
        r=row(load('retrieval_summary.csv'),'BM25'); vals=[r[c] if c!='recall@50' else .7701 for c in metriccols]; src='retrieval_summary.csv; Recall@50 from report Table 4.4, printed p.37'
    elif k=='exp10':
        r=load('retrieval_summary_experiment_5.csv'); assert len(r)==1 and r.num_queries.iloc[0]==1957; vals=r.iloc[0][metriccols].tolist(); src='retrieval_summary_experiment_5.csv'
    else: vals,src=transcribed[k]; src='4940_Report.pdf, '+src
    single.append(dict(condition=k,label=labels[k],num_queries=1957,source=src,**dict(zip(metriccols,vals))))
single=pd.DataFrame(single).set_index('condition'); single.to_csv(data/'single_gold_metrics.csv')
# Map physical experiment IDs. Multiple-gold CSVs are authoritative, not report tables.
map_multi={'bm25':(6,'BM25'),'mm50':(7,'BM25_Top50_plus_mMARCO_MiniLM'),'bge50':(7,'BM25_Top50_plus_BGE_M3'),'e5':(8,'Dense_multilingual_E5_base'),'bge':(8,'Dense_BGE_M3'),'rrfe5':(8,'Hybrid_RRF_BM25_E5_base'),'rrfbge':(8,'Hybrid_RRF_BM25_BGE_M3'),'bge100':(9,'BM25_Top100_plus_BGE_M3'),'exp10':(10,'Hybrid_RRF_BM25_BGE_M3_Top50_plus_BGE_Reranker')}
multi=[]
for k,(n,m) in map_multi.items():
    filename=f'retrieval_summary_experiment_{n}.csv'; df=load(filename)
    for typ,count in [('all',2004),('alternative_evidence',1020),('complementary_evidence',984)]:
        r=row(df,m,typ); assert r.num_queries==count; vals={c:r[c] for c in df.columns if c.startswith(('recall@','hit@','mrr@','ndcg@','complete_evidence@','evidence_coverage@'))}; vals.update({c:r.get(c,np.nan) for c in ['avg_rerank_latency_ms','candidate_top_n','timing_scope']}); multi.append(dict(condition=k,label=labels[k],question_type=typ,num_queries=count,source=filename,**vals))
multi=pd.DataFrame(multi); multi.to_csv(data/'multiple_gold_metrics.csv',index=False); mg=multi[multi.question_type.eq('all')].set_index('condition').loc[keys]
gen=load('generation_summary.csv'); answers=load('generation_answers.csv'); assert len(answers)==1100 and not answers.duplicated(['condition','qa_id']).any(); assert set(answers.condition)==set(gkeys)
assert answers.groupby('condition').qa_id.nunique().eq(100).all(); assert len({frozenset(x.qa_id) for _,x in answers.groupby('condition')})==1
assert answers.groupby(['condition','question_type']).size().eq(50).all()
for _,r in gen.iterrows():
    a=answers[answers.condition.eq(r.condition)]; a=a if r.question_type=='all' else a[a.question_type.eq(r.question_type)]
    assert len(a)==r.num_answers
    for c,sc in [('normalized_em','mean_normalized_em'),('token_f1','mean_token_f1'),('evidence_coverage','mean_evidence_coverage'),('complete_evidence','mean_complete_evidence'),('generation_wall_seconds','mean_generation_wall_seconds')]: assert np.isclose(a[c].mean(),r[sc]),(r.condition,c)
gen.to_csv(data/'generation_metrics.csv',index=False); g=gen[gen.question_type.eq('all')].set_index('condition').loc[gkeys]
# Titles, axes, notes and layout shared across publication figures.
index=[]
def make(title,subtitle,figsize=(11.4,6.5)):
    fig,ax=plt.subplots(figsize=figsize); ax.set_title(title,loc='left',pad=25); ax.text(0,1.015,subtitle,transform=ax.transAxes,fontsize=10,color='#505966',va='bottom'); return fig,ax
def save(fig,name,desc,source,note=''):
    fig.tight_layout(rect=(0,0.05 if note else 0,1,1));
    if note: fig.text(.025,.018,note,fontsize=9,color='#505966',va='bottom')
    for ext in ['png','svg']: fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.18)
    plt.close(fig); index.append((name,desc,source))
def percent(ax,x=False,maxval=100):
    if x: ax.set_xlim(0,maxval); ax.xaxis.set_major_formatter(PercentFormatter(100)); ax.grid(axis='x',alpha=.20)
    else: ax.set_ylim(0,maxval); ax.yaxis.set_major_formatter(PercentFormatter(100)); ax.grid(axis='y',alpha=.20)
def lines(df,metric,klist,title,subtitle,name,source,note=''):
    fig,ax=make(title,subtitle,(11.5,6.3))
    for i,k in enumerate(keys): ax.plot(klist,100*df.loc[k,[f'{metric}@{v}' for v in klist]].astype(float),label=labels[k],color=colors[k],marker=markers[i],linestyle=styles[i],linewidth=2.8 if k=='exp10' else 1.8,markersize=7)
    ax.set_xscale('log'); ax.set_xticks(klist,labels=[str(x) for x in klist]); ax.minorticks_off(); ax.set_xlabel('Retrieved passages (K)'); ax.set_ylabel('Recall' if metric=='recall' else 'Complete evidence'); percent(ax); ax.legend(loc='center left',bbox_to_anchor=(1.015,.5),frameon=False); save(fig,name,title,source,note)
def grouped(df,cols,legend,title,subtitle,name,source,note='',scale=100,groups=None):
    fig,ax=make(title,subtitle,(11.6,max(5.2,.49*len(df)+2.0))); y=np.arange(len(df)); width=.34 if len(cols)==2 else .24
    for i,(c,lab) in enumerate(zip(cols,legend)):
        vals=df[c].to_numpy(float)*scale; b=ax.barh(y+(i-(len(cols)-1)/2)*width,vals,height=width*.90,label=lab,color=['#527a9d','#d18b42','#647d66'][i]); ax.bar_label(b,labels=[f'{v:.1f}' if np.isfinite(v) else '' for v in vals],padding=3,fontsize=9)
    ax.set_yticks(y,labels=groups if groups is not None else [labels[k] for k in df.index]); ax.invert_yaxis(); percent(ax,x=True,maxval=110); ax.set_xticks(np.arange(0,101,20)); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.065),ncol=len(cols),frameon=False); save(fig,name,title,source,note)
def bars(df,c,title,subtitle,name,source,note='',scale=100,unit='%',maxval=100,order=False):
    if order: df=df.sort_values(c,ascending=False)
    fig,ax=make(title,subtitle,(10.8,max(4.6,.43*len(df)+2))); y=np.arange(len(df)); vals=df[c].to_numpy(float)*scale; b=ax.barh(y,vals,color=[colors[k] for k in df.index],height=.63); ax.set_yticks(y,labels=[labels[k] for k in df.index]); ax.invert_yaxis(); ax.bar_label(b,labels=[f'{v:.2f}{unit}' for v in vals],padding=4,fontsize=10); ax.set_xlim(0,maxval); ax.grid(axis='x',alpha=.20); ax.set_xlabel('Mean generation latency (seconds)' if unit==' s' else 'Score (%)' if unit=='%' else 'Mean reranking latency (seconds)'); save(fig,name,title,source,note)
lines(single,'recall',ks,'Single-gold retrieval: recall at K','1,957 questions | Nine retained retrieval configurations','01_single_gold_recall','single_gold_metrics.csv','Common reported cutoffs only; archived report values rounded to four decimals.')
lines(mg,'recall',[1,3,5,10,20,50],'Multiple-gold retrieval: recall at K','2,004 questions | Macro-average fraction of annotated chunks retrieved','02_multiple_gold_recall','multiple_gold_metrics.csv')
grouped(single,['mrr@10','ndcg@10'],['MRR@10','nDCG@10'],'Single-gold ranking quality','1,957 questions | Common cutoff K = 10','03a_single_gold_ranking','single_gold_metrics.csv','Some values transcribed from archived report tables (four-decimal precision).')
grouped(mg,['mrr@10','ndcg@10'],['MRR@10','nDCG@10'],'Multiple-gold ranking quality','2,004 questions | Common cutoff K = 10','03b_multiple_gold_ranking','multiple_gold_metrics.csv')
lines(mg,'complete_evidence',[1,3,5,10,20,50],'Multiple-gold retrieval: complete evidence at K','2,004 questions | All annotated evidence groups satisfied','04_complete_evidence','multiple_gold_metrics.csv')
sub=multi.pivot(index='condition',columns='question_type',values='complete_evidence@10').loc[keys]; grouped(sub,['alternative_evidence','complementary_evidence'],['Alternative (n=1,020)','Complementary (n=984)'],'Complete evidence by question type','Multiple-gold evaluation | Complete Evidence@10','05_evidence_by_type','multiple_gold_metrics.csv','Alternative requires one supported fact; complementary requires every evidence group.')
lat=mg.loc[['mm50','bge50','bge100','exp10']].copy(); lat['label']= [f'{labels[k]} ({int(lat.loc[k,"candidate_top_n"])} pairs)' for k in lat.index]; fig,ax=make('Recorded reranking latency','Multiple-gold evaluation | Mean seconds per query, cached candidates',(11,4.7)); y=np.arange(len(lat)); vals=lat.avg_rerank_latency_ms/1000; b=ax.barh(y,vals,color=[colors[k] for k in lat.index]); ax.set_yticks(y,labels=lat.label); ax.invert_yaxis(); ax.bar_label(b,labels=[f'{v:.2f} s | Recall@10 {r*100:.1f}%' for v,r in zip(vals,lat['recall@10'])],padding=5,fontsize=10); ax.set_xlim(0,9.2); ax.set_xlabel('Mean reranking latency (seconds)'); ax.grid(axis='x',alpha=.2); save(fig,'06_reranking_efficiency','Reranking latency and Recall@10','multiple_gold_metrics.csv','Recorded stage times, not end-to-end. Exp7/9 prediction only; Exp10 includes pair construction and sorting. Run conditions differ.')
bars(g,'mean_token_f1','End-to-end generation: token F1','100 questions per condition | Fixed Qwen3.5-4B generator','07_generation_f1','generation_metrics.csv','Token overlap, not a direct measurement of semantic correctness.',maxval=68,order=True)
bars(g,'mean_normalized_em','End-to-end generation: exact match','100 questions per condition | Normalized exact match','08_generation_em','generation_metrics.csv','Exact match is sensitive to answer wording.',maxval=8,order=True)
grouped(g.drop(index='none'),['mean_evidence_coverage','mean_complete_evidence'],['Evidence coverage','Complete evidence'],'Evidence supplied for generation','100 questions per condition | Top-three passage cap','09_generation_evidence','generation_metrics.csv','Generator-only condition excluded: no supplied evidence. Gold evidence is an oracle reference.')
sub=gen.pivot(index='condition',columns='question_type',values='mean_token_f1').loc[gkeys]; grouped(sub,['alternative_evidence','complementary_evidence'],['Alternative (n=50)','Complementary (n=50)'],'Generation F1 by question type','Fixed generator | Balanced 100-question sample','10_generation_f1_by_type','generation_metrics.csv')
a=answers[answers.condition.isin(keys)]; agg=a.groupby(['question_type','complete_evidence']).token_f1.agg(['size','mean']).reset_index(); agg.to_csv(data/'f1_by_evidence_completeness.csv',index=False); p=agg.pivot(index='question_type',columns='complete_evidence',values='mean').loc[['alternative_evidence','complementary_evidence']]; p.columns=['incomplete','complete']; grouped(p,['incomplete','complete'],['Incomplete evidence','Complete evidence'],'Answer F1 and evidence completeness','900 retrieval-assisted answers | Pooled over nine retrieval conditions','11_f1_by_evidence_completeness','f1_by_evidence_completeness.csv','Descriptive association only. Alternative: n=94 incomplete / 356 complete; complementary: n=256 / 194.',groups=['Alternative evidence','Complementary evidence'])
bars(g,'mean_generation_wall_seconds','Generation latency by condition','100 questions per condition | Mean wall time per generation request','12_generation_latency','generation_metrics.csv','Excludes retrieval; not full online RAG response latency.',scale=1,unit=' s',maxval=2.35)
# Corrected single-gold candidate depth figure, using archived Table 4.4.
candidate=pd.DataFrame({'candidate_pool_size':[50,100,200],'candidate_recall':[.7701,.8155,.8447],'source':['4940_Report.pdf Table 4.4 (printed p.37)']*3}); candidate.to_csv(data/'single_gold_candidate_expansion.csv',index=False)
fig,ax=make('BM25 candidate expansion: single-gold recall','1,957 questions | Candidate pool before reranking',(8.6,5.2)); ax.plot(candidate.candidate_pool_size,100*candidate.candidate_recall,marker='o',markersize=8,linewidth=2.5,color='#527a9d');
for _,r in candidate.iterrows(): ax.annotate(f'{100*r.candidate_recall:.2f}%',(r.candidate_pool_size,100*r.candidate_recall),xytext=(0,9),textcoords='offset points',ha='center')
ax.set_xticks([50,100,200]); ax.set_xlim(35,215); ax.set_xlabel('BM25 candidate pool size'); ax.set_ylabel('Candidate recall'); percent(ax); save(fig,'13_corrected_bm25_candidate_expansion','Corrected candidate expansion chart','single_gold_candidate_expansion.csv','Source: pre-defence Table 4.4; report values rounded to four decimals. No rerun.')
pd.DataFrame(index,columns=['figure','description','source_data']).to_csv(out/'figure_index.csv',index=False)
print(f'Created {len(index)} figures, each as PNG and SVG; data and figure index saved.')
