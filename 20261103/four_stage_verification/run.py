"""Local, reproducible four-stage diagnostic. No source data or previous output edits.
Run: ./rakuten-env/bin/python 20261103/four_stage_verification/run.py --stage all
"""
from pathlib import Path
import os,sys,json,time,itertools,argparse,hashlib
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261029/six_step_diagnostics'))
import analyze as a
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,binomtest
from sklearn.metrics import f1_score,confusion_matrix
import joblib

L=np.array(['低','中','高']); D={}; MEM={}; T0=time.monotonic()
def log(s):print(f'{time.monotonic()-T0:.1f}s {s}',flush=True)
def save(d,n):pd.DataFrame(d).to_csv(OUT/(n+'.csv'),index=False,encoding='utf-8-sig')
def dump(x,n):(OUT/(n+'.json')).write_text(json.dumps(x,ensure_ascii=False,indent=2))
def bh(p):
    p=np.asarray(p,float);q=np.full(len(p),np.nan);ix=np.flatnonzero(np.isfinite(p));order=ix[np.argsort(p[ix])]
    q[order]=np.minimum.accumulate((p[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1].clip(0,1)
    return q
def stat(y,p):
    cm=confusion_matrix(y,p,labels=L)
    return dict(n=len(y),correct=int(np.trace(cm)),accuracy=float(np.trace(cm)/len(y)),macro_f1=float(f1_score(y,p,labels=L,average='macro',zero_division=0)),middle_recall=float(cm[1,1]/cm[1].sum()) if cm[1].sum() else np.nan,cm=json.dumps(cm.tolist()))
def cfg(vad='winner',mode='audio1',unit='feature_mean',correction='raw',C=.1,qcenter=False):return (vad,mode,unit,correction,C,qcenter)
def init():
    a.r.init();g=a.r.G
    global META,IDS,OLD,NEW
    META=g['d'].drop_duplicates('participant_id').set_index('participant_id').sort_index()
    IDS=META.index.tolist();OLD=META.index[META.cohort=='old20'].tolist();NEW=META.index[META.cohort=='new8'].tolist()
    for name,c in [('base',a.BASE),('winner',a.WIN)]:
        v,_=a.r.features(c);assert v is not None
        D[name]=dict(answer=v[g['aidx']],normal=v[g['nidx']])
    dump(dict(primary='mean continuous speech only, participant label; fixed two text features in fusion',candidate_vad=dict(base=a.BASE,winner=a.WIN),feature_names=a.r.F,text_names=a.r.b.TEXT,
      classifier='SimpleImputer median -> RobustScaler -> multinomial L2 logistic regression, balanced, C=.1 unless stage2, max_iter3000 seed42',
      primary_question_correction=False,secondary_3feature_question_correction=True,
      evaluation=['old20_LOPO','all28_LOPO','old20_to_new8'],selection='accuracy, then Macro-F1, then listed order',
      warning='All28 historically inspected; no independent confirmation. No label or participant exclusions. New8 high=0. Time features energy activity not verified speech/cognition.'),'protocol')
    log('Initialized old20/new8, 168 answers, 196 cached recordings')
def truth(ids):return META.loc[list(ids),'true_label'].to_numpy()
def aggregate(p,unit):
    if unit=='prob_mean':return p.mean(0)
    return a.m.aggregate(p)
def infer(train,test,c,details=False,omit=None,normal_override=None):
    """Preprocessing always fit on training participants. Cached immutable probabilities."""
    train=tuple(sorted(train));test=tuple(sorted(test));key=(train,test,c)
    if not details and omit is None and normal_override is None and key in MEM:return MEM[key]
    assert not(set(train)&set(test))
    vad,mode,unit,correction,C,qcenter=c;g=a.r.G
    tr=np.flatnonzero(np.isin(g['who'],train));te=np.flatnonzero(np.isin(g['who'],test))
    x=D[vad]['answer'].copy();n=D[vad]['normal'] if normal_override is None else normal_override
    floors=np.maximum(np.median(abs(n[tr]),axis=0)*.1,.001)
    if correction=='difference':x=x-n
    if correction=='relative':x=(x-n)/(abs(n)+floors)
    if qcenter:
        for q in sorted(set(g['q'])):x[g['q']==q]-=np.median(x[tr[g['q'][tr]==q]],axis=0)
    if mode.endswith('1'):x=x[:,[1]]
    if mode=='text':xx=g['text']
    elif mode.startswith('audio'):xx=x
    else:xx=np.c_[g['text'],x]
    model=a.m.classifier();model.set_params(**{list(model.named_steps)[-1]+'__C':C})
    if unit=='feature_mean':
        xt=np.array([xx[g['who']==pid].mean(0) for pid in train]);yt=truth(train)
        xe=np.array([xx[(g['who']==pid)&(g['q']!=omit)].mean(0) if omit is not None else xx[g['who']==pid].mean(0) for pid in test])
        model.fit(xt,yt);p=a.m.probabilities(model,xe);ap=None
    else:
        model.fit(xx[tr],g['y'][tr]);ap=a.m.probabilities(model,xx[te]);p=np.array([aggregate(ap[(g['who'][te]==pid)&(g['q'][te]!=omit)] if omit is not None else ap[g['who'][te]==pid],unit) for pid in test])
    if details:return p,ap,te
    if omit is None and normal_override is None:MEM[key]=p
    return p
def folds(scope):
    if scope=='old20_to_new8':return [(OLD,NEW)]
    ids=OLD if scope=='old20_LOPO' else IDS
    return [([z for z in ids if z!=pid],[pid]) for pid in ids]
def evaluate(c,name,scopes=('old20_LOPO','all28_LOPO','old20_to_new8'),details=False):
    rows=[];arows=[]
    for scope in scopes:
        for tr,te in folds(scope):
            if details:p,ap,ix=infer(tr,te,c,details=True)
            else:p=infer(tr,te,c);ap=None
            for pid,pp in zip(sorted(te),p):rows.append(dict(condition=name,scope=scope,participant_id=pid,cohort=META.loc[pid,'cohort'],truth=META.loc[pid,'true_label'],predicted=L[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2]))
            if ap is not None:
                for i,pp in zip(ix,ap):arows.append(dict(condition=name,scope=scope,participant_id=a.r.G['who'][i],question_id=a.r.G['q'][i],truth=a.r.G['y'][i],predicted=L[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2],confidence=float(pp.max())))
    return rows,arows
def summarize(rows):
    d=pd.DataFrame(rows);out=[]
    for (name,scope),z in d.groupby(['condition','scope'],sort=False):out.append(dict(condition=name,scope=scope,**stat(z.truth,z.predicted)))
    return pd.DataFrame(out)
def paired(rows,reference,alternative,scope,seed=20261103):
    d=pd.DataFrame(rows);x=d[(d.condition==reference)&(d.scope==scope)].set_index('participant_id').sort_index();y=d[(d.condition==alternative)&(d.scope==scope)].set_index('participant_id').reindex(x.index)
    assert len(x)>0 and not y.predicted.isna().any()
    delta=(y.predicted==y.truth).astype(int).to_numpy()-(x.predicted==x.truth).astype(int).to_numpy()
    up=int((delta>0).sum());down=int((delta<0).sum());rng=np.random.default_rng(seed)
    ci=np.quantile(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1),[.025,.975])
    detail=[]
    for pid,aa,bb,dd in zip(x.index,x.predicted,y.predicted,delta):detail.append(dict(scope=scope,reference=reference,alternative=alternative,participant_id=pid,truth=x.loc[pid,'truth'],before=aa,after=bb,change=int(dd),prediction_changed=aa!=bb))
    return dict(scope=scope,reference=reference,alternative=alternative,improved=up,worsened=down,accuracy_delta=delta.mean(),ci_low=ci[0],ci_high=ci[1],mcnemar_exact_p=float(binomtest(up,up+down,.5).pvalue) if up+down else 1.),detail
def extract_segment(y):
    g=a.r.G;db=20*np.log10(a.r.librosa.feature.rms(y=y,frame_length=512,hop_length=160,center=True)[0]+1e-10)
    keep={k:g[k] for k in ['db','qlo','qhi','peaks']}
    try:
        g.update(db=[db],qlo=np.array([np.percentile(db,10)]),qhi=np.array([np.percentile(db,90)]),peaks=np.array([db.max()]))
        v,_=a.r.features(a.WIN)
        return v[0] if v is not None else np.full(3,np.nan)
    finally:g.update(keep)
def stage1():
    log('STAGE1 baseline diagnostics start');g=a.r.G;qc=pd.read_csv(a.r.OUT/'source_hashes_private.csv');seg=[]
    for pid in IDS:
        i=np.flatnonzero(g['who']==pid)[0];ni=g['nidx'][i];y,_=a.r.librosa.load(qc.iloc[ni].path,sr=16000,mono=True);dur=len(y)/16000
        for part,start in [('first10',0.),('middle10',max(0,(dur-10)/2)),('last10',max(0,dur-10))]:
            if dur<10:vals=np.full(3,np.nan)
            else:vals=extract_segment(y[round(start*16000):round((start+10)*16000)])
            seg.append(dict(participant_id=pid,cohort=META.loc[pid,'cohort'],part=part,full_duration=dur,start=start,end=min(dur,start+10),overlap_possible=dur<30,sufficient=bool(dur>=10 and np.isfinite(vals).all()),**dict(zip(a.r.F,vals))))
    seg=pd.DataFrame(seg);save(seg,'01_equal10s_baseline_segments')
    scores=pd.read_csv(ROOT/'20261028/cohort_audit/participant_features.csv').set_index('participant_id').test_score
    x=np.array([D['winner']['answer'][g['who']==pid].mean(0) for pid in IDS]);n=np.array([D['winner']['normal'][g['who']==pid][0] for pid in IDS]);out=[];participants=[]
    for cohort,ids in [('old20',OLD),('new8',NEW),('all28',IDS)]:
        pos=[IDS.index(pid) for pid in ids];s=scores.loc[ids].to_numpy();floor=np.maximum(np.median(abs(n[pos]),axis=0)*.1,.001)
        for j,f in enumerate(a.r.F):
            vals=dict(answer=x[pos,j],baseline=n[pos,j],difference=x[pos,j]-n[pos,j],relative=(x[pos,j]-n[pos,j])/(abs(n[pos,j])+floor[j]))
            for form,v in vals.items():
                rho,p=spearmanr(v,s);loo=[spearmanr(np.delete(v,k),np.delete(s,k)).statistic for k in range(len(ids))]
                out.append(dict(cohort=cohort,feature=f,form=form,n=len(ids),rho=rho,p=p,loo_min=np.nanmin(loo),loo_max=np.nanmax(loo)))
                for pid,vv in zip(ids,v):participants.append(dict(cohort_scope=cohort,participant_id=pid,feature=f,form=form,value=vv,score=scores[pid]))
            rho,p=spearmanr(x[pos,j],n[pos,j]);out.append(dict(cohort=cohort,feature=f,form='answer_vs_baseline',n=len(ids),rho=rho,p=p,loo_min=np.nan,loo_max=np.nan))
    out=pd.DataFrame(out);out['bh_q']=bh(out.p);save(out,'01_correlations');save(participants,'01_participant_values')
    stability=[]
    for pid,z in seg.groupby('participant_id'):
        for f in a.r.F:
            vals=z[f].to_numpy();full=n[IDS.index(pid),a.r.F.index(f)]
            stability.append(dict(participant_id=pid,cohort=META.loc[pid,'cohort'],feature=f,full_value=full,segment_min=np.nanmin(vals),segment_max=np.nanmax(vals),segment_range=np.nanmax(vals)-np.nanmin(vals),range_over_full=(np.nanmax(vals)-np.nanmin(vals))/(abs(full)+.001)))
    save(stability,'01_segment_stability')
    rows=[];changes=[];comparisons=[]
    for cor in ['raw','difference','relative']:
        rr,_=evaluate(cfg(correction=cor),'full_'+cor);rows+=rr
    # Replace only baseline run mean; never replace onset by time inside a cropped segment.
    for part in ['first10','middle10','last10']:
        z=seg[seg.part==part].set_index('participant_id');valid=z.sufficient.all()
        if not valid:log('Skip complete cohort segment inference '+part+' because insufficient recording');continue
        nn=D['winner']['normal'].copy();nn[:,1]=[z.loc[pid,a.r.F[1]] for pid in g['who']]
        for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
            for tr,te in folds(scope):
                p=infer(tr,te,cfg(correction='relative'),normal_override=nn)
                for pid,pp in zip(sorted(te),p):rows.append(dict(condition=part+'_relative',scope=scope,participant_id=pid,cohort=META.loc[pid,'cohort'],truth=META.loc[pid,'true_label'],predicted=L[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2]))
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for alt in ['full_difference','full_relative',*[p+'_relative' for p in ['first10','middle10','last10'] if p+'_relative' in {r['condition'] for r in rows}]]:
            c,d=paired(rows,'full_raw',alt,scope);comparisons.append(c);changes+=d
    save(rows,'01_predictions');save(summarize(rows),'01_metrics');save(comparisons,'01_paired_comparisons');save(changes,'01_participant_changes')
    log('STAGE1 complete')

def selection(pool,candidates,tag,rankrows):
    ranks=[];yy=truth(pool)
    for ci,c in enumerate(candidates):
        pp=np.vstack([infer([z for z in pool if z!=pid],[pid],c) for pid in pool]);yp=L[pp.argmax(1)];s=stat(yy,yp)
        ranks.append(dict(tag=tag,candidate=ci,config=json.dumps(c),**s))
    order=sorted(range(len(ranks)),key=lambda i:(-ranks[i]['correct'],-ranks[i]['macro_f1'],i))
    for k,i in enumerate(order):ranks[i]['rank']=k+1
    rankrows+=ranks
    return order[0],ranks[order[0]],ranks[order[1]]
def stage2():
    log('STAGE2 selection stability start');candidates=[cfg(vad,unit=unit,correction=cor,C=C) for vad,unit,cor,C in itertools.product(['base','winner'],['feature_mean','prob_weighted'],['raw','relative'],[.1,.03,.3])]
    rankrows=[];choices=[];pred=[]
    for group,pool in [('old20',OLD),('all28',IDS)]:
        full,top,second=selection(pool,candidates,group+'_full',rankrows)
        choices.append(dict(group=group,heldout='none_full_selection',candidate=full,config=json.dumps(candidates[full]),inner_correct=top['correct'],second_correct=second['correct'],gap_correct=top['correct']-second['correct'],same_as_full=True))
        if group=='old20':
            p=infer(pool,NEW,candidates[full])
            for pid,pp in zip(NEW,p):pred.append(dict(condition='selected_old20_to_new8',scope='old20_to_new8',participant_id=pid,cohort='new8',truth=META.loc[pid,'true_label'],predicted=L[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2]))
        for k,pid in enumerate(pool):
            tr=[z for z in pool if z!=pid];ix,top,second=selection(tr,candidates,group+'_omit_'+pid,rankrows)
            choices.append(dict(group=group,heldout=pid,candidate=ix,config=json.dumps(candidates[ix]),inner_correct=top['correct'],second_correct=second['correct'],gap_correct=top['correct']-second['correct'],same_as_full=ix==full))
            pp=infer(tr,[pid],candidates[ix])[0];pred.append(dict(condition='nested_'+group,scope=group+'_LOPO',participant_id=pid,cohort=META.loc[pid,'cohort'],truth=META.loc[pid,'true_label'],predicted=L[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2]))
            if (k+1)%4==0:log(f'STAGE2 {group} {k+1}/{len(pool)} cache={len(MEM)}')
    save(rankrows,'02_all_candidate_ranks');save(choices,'02_choices');save(pred,'02_predictions');save(summarize(pred),'02_metrics')
    z=pd.DataFrame(choices);save(z[z.heldout!='none_full_selection'].groupby(['group','config']).size().reset_index(name='selected_count'),'02_selection_frequency')
    joblib.dump(MEM,OUT/'prediction_cache.joblib',compress=3);log('STAGE2 complete')

def stage3():
    log('STAGE3 aggregation start');rows=[];answers=[];configs={};omitrows=[];pairs=[];changes=[]
    for vad,cor,unit in itertools.product(['base','winner'],['raw','difference','relative'],['feature_mean','prob_mean','prob_weighted']):
        name=vad+'_'+cor+'_'+unit;c=cfg(vad,unit=unit,correction=cor);configs[name]=c
        rr,aa=evaluate(c,name,details=True);rows+=rr;answers+=aa
    for name in ['winner_raw_feature_mean','winner_raw_prob_mean','winner_raw_prob_weighted','winner_relative_feature_mean','winner_relative_prob_weighted']:
        c=configs[name]
        for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
            for tr,te in folds(scope):
                original=infer(tr,te,c)
                for q in sorted(set(a.r.G['q'])):
                    p=infer(tr,te,c,omit=q)
                    for pid,before,after in zip(sorted(te),original,p):omitrows.append(dict(condition=name,scope=scope,participant_id=pid,question_id_omitted=q,truth=META.loc[pid,'true_label'],original=L[before.argmax()],predicted=L[after.argmax()],flip=before.argmax()!=after.argmax(),l1_probability_change=float(abs(before-after).sum())))
    for scope,vad,cor in itertools.product(['old20_LOPO','all28_LOPO','old20_to_new8'],['base','winner'],['raw','difference','relative']):
        for other in ['prob_mean','prob_weighted']:
            c,d=paired(rows,vad+'_'+cor+'_feature_mean',vad+'_'+cor+'_'+other,scope);pairs.append(c);changes+=d
    save(rows,'03_predictions');save(summarize(rows),'03_metrics');save(answers,'03_answer_probabilities');save(omitrows,'03_leave_one_answer_out');save(pairs,'03_paired_comparisons');save(changes,'03_participant_changes')
    z=pd.DataFrame(answers);z['correct']=(z.predicted==z.truth).astype(int);z['confidence_bin']=pd.cut(z.confidence,[0,.4,.6,.8,1],include_lowest=True).astype(str)
    save(z.groupby(['condition','scope','confidence_bin']).agg(n=('correct','size'),answer_personlabel_agreement=('correct','mean'),mean_confidence=('confidence','mean')).reset_index(),'03_confidence_reliability')
    log('STAGE3 complete')

def stage4():
    log('STAGE4 text/audio/fusion start');rows=[];allranks=[];choices=[]
    modes=['text','audio1','fusion1']
    for unit,cor,mode in itertools.product(['feature_mean','prob_mean','prob_weighted'],['raw','difference','relative'],modes):
        if mode=='text' and cor!='raw':continue
        name=mode+'_'+cor+'_'+unit;rr,_=evaluate(cfg(mode=mode,unit=unit,correction=cor),name);rows+=rr
    # Nested selection with exactly the same correction/aggregation menu for audio1/fusion1.
    for mode in modes:
        candidates=[cfg(mode=mode,unit=u,correction=cor) for u,cor in itertools.product(['feature_mean','prob_mean','prob_weighted'],['raw'] if mode=='text' else ['raw','difference','relative'])]
        ix,top,_=selection(OLD,candidates,mode+'_old20_full',allranks)
        pp=infer(OLD,NEW,candidates[ix]);choices.append(dict(mode=mode,scope='old20_to_new8',heldout='new8',config=json.dumps(candidates[ix]),inner_accuracy=top['accuracy']))
        for pid,p in zip(NEW,pp):rows.append(dict(condition='nested_'+mode,scope='old20_to_new8',participant_id=pid,cohort='new8',truth=META.loc[pid,'true_label'],predicted=L[p.argmax()],p_low=p[0],p_mid=p[1],p_high=p[2]))
        for scope in ['old20_LOPO','all28_LOPO']:
            for k,(tr,te) in enumerate(folds(scope)):
                ix,top,_=selection(tr,candidates,mode+'_'+scope+'_omit_'+te[0],allranks);p=infer(tr,te,candidates[ix])[0];pid=te[0]
                choices.append(dict(mode=mode,scope=scope,heldout=pid,config=json.dumps(candidates[ix]),inner_accuracy=top['accuracy']))
                rows.append(dict(condition='nested_'+mode,scope=scope,participant_id=pid,cohort=META.loc[pid,'cohort'],truth=META.loc[pid,'true_label'],predicted=L[p.argmax()],p_low=p[0],p_mid=p[1],p_high=p[2]))
                if (k+1)%7==0:log(f'STAGE4 {mode} {scope} {k+1}')
    # Legacy three-feature method separately, retaining question median correction.
    for mode in ['text','audio3','fusion3']:
        rr,_=evaluate(cfg(mode=mode,unit='prob_weighted',correction='relative' if mode!='text' else 'raw',qcenter=mode!='text'),'legacy3_'+mode);rows+=rr
    comparisons=[];changes=[]
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for unit,cor in itertools.product(['feature_mean','prob_mean','prob_weighted'],['raw','difference','relative']):
            c,d=paired(rows,'text_raw_'+unit,'fusion1_'+cor+'_'+unit,scope);comparisons.append(c);changes+=d
        for ref,alt in [('nested_text','nested_fusion1'),('nested_text','nested_audio1'),('legacy3_text','legacy3_fusion3')]:
            c,d=paired(rows,ref,alt,scope);comparisons.append(c);changes+=d
    comparisons=pd.DataFrame(comparisons);comparisons['bh_q']=bh(comparisons.mcnemar_exact_p)
    save(rows,'04_predictions');save(summarize(rows),'04_metrics');save(allranks,'04_candidate_ranks');save(choices,'04_choices');save(comparisons,'04_paired_comparisons');save(changes,'04_participant_changes')
    joblib.dump(MEM,OUT/'prediction_cache.joblib',compress=3);log('STAGE4 complete')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',default='all',choices=['all','1','2','3','4']);args=parser.parse_args()
    OUT.mkdir(exist_ok=True);init()
    sourcepaths=[a.r.OUT/'energy_cache.npz',a.r.OUT/'input_snapshot.csv',a.r.OUT/'recording_map.csv',ROOT/'20261019/comprehension_models/model_utils.py',ROOT/'20261028/extended_vad_search/run.py']
    hashes={str(p.relative_to(ROOT)):a.m.sha256(p) for p in sourcepaths}
    if (OUT/'prediction_cache.joblib').exists():MEM.update(joblib.load(OUT/'prediction_cache.joblib'));log('Loaded own inference cache '+str(len(MEM)))
    for i,fun in enumerate([stage1,stage2,stage3,stage4],1):
        if args.stage in ['all',str(i)]:fun()
    assert all(a.m.sha256(ROOT/p)==h for p,h in hashes.items())
    dump(dict(stage=args.stage,seconds=time.monotonic()-T0,source_hashes=hashes,originals_unchanged=True,external_services_used=False),'completed_'+args.stage)
    log('DONE')
if __name__=='__main__':main()
