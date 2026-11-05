"""Nested participant-held-out gates for separately trained text/audio probabilities.
No original data/model edits, remote calls, relabeling or heldout gate optimization.
"""
from pathlib import Path
import os,sys,json,time,itertools
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'20261029/six_step_diagnostics'));import analyze as a
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix,f1_score
from scipy.stats import binomtest
L=np.array(['低','中','高']);QS=['q'+str(i) for i in range(1,7)];CACHE={};START=time.monotonic()
RULES=['margin_low','disagree','margin_low_disagree','margin_low_diverse','margin_low_disagree_diverse']
WEIGHTS=[.25,.5,.75];QUANTILES=[.25,.5,.75];TEMPERATURES=[1.,.5,.75,1.5,2.]
def log(s):print(f'{time.monotonic()-START:.1f}s {s}',flush=True)
def save(x,name):pd.DataFrame(x).to_csv(O/(name+'.csv'),index=False,encoding='utf-8-sig')
def dump(x,name):(O/(name+'.json')).write_text(json.dumps(x,ensure_ascii=False,indent=2))
def agg(p):
    z=np.sort(p,axis=-1);w=np.maximum(z[:,:,-1]-z[:,:,-2],.05)
    return (p*w[:,:,None]).sum(1)/w.sum(1)[:,None]
def temp(p,t):
    z=np.log(np.clip(p,1e-12,1))/t;z-=z.max(axis=-1,keepdims=True);z=np.exp(z);return z/z.sum(axis=-1,keepdims=True)
def margin(p):z=np.sort(p,axis=-1);return z[...,-1]-z[...,-2]
def diversity(p):return np.array([1-np.bincount(z.argmax(1),minlength=3).max()/6 for z in p])
def stat(y,p):
    yp=L[p.argmax(-1)] if np.ndim(p)>1 else p;cm=confusion_matrix(y,yp,labels=L)
    return dict(n=len(y),correct=int(np.trace(cm)),accuracy=float(np.trace(cm)/len(y)),macro_f1=float(f1_score(y,yp,labels=L,average='macro',zero_division=0)),middle_recall=float(cm[1,1]/cm[1].sum()) if cm[1].sum() else np.nan,cm=json.dumps(cm.tolist()))
def truth(ids):return META.loc[list(ids),'true_label'].to_numpy()
def infer(train,test,early=False):
    train=tuple(sorted(train));test=tuple(sorted(test));key=(train,test)
    if not early and key in CACHE:return CACHE[key]
    g=a.r.G;tr=np.flatnonzero(np.isin(g['who'],train));te=np.array([LOOKUP[(pid,q)] for pid in test for q in QS]);assert not set(g['who'][tr])&set(g['who'][te])
    n=NORMAL;x=(ANSWER-n)/(abs(n)+np.maximum(np.median(abs(n[tr]),axis=0)*.1,.001))
    for q in QS:x[g['q']==q]-=np.median(x[tr[g['q'][tr]==q]],axis=0)
    outputs=[]
    for xx in [g['text'],x]+([np.c_[g['text'],x]] if early else []):
        model=a.m.classifier().fit(xx[tr],g['y'][tr]);outputs.append(a.m.probabilities(model,xx[te]).reshape(len(test),6,3))
    if not early:CACHE[key]=outputs
    return outputs
def inner(pool):
    z=[infer([x for x in pool if x!=pid],[pid]) for pid in pool]
    return np.concatenate([v[0] for v in z]),np.concatenate([v[1] for v in z])
def calibrate(p,y):
    iy=np.array([list(L).index(z) for z in y]);losses=[float(-np.log(np.clip(temp(p,t)[np.arange(len(y)),iy],1e-12,1)).mean()) for t in TEMPERATURES]
    return TEMPERATURES[int(np.argmin(losses))],losses
def gate_mask(rule,pt,pa,div,threshold):
    low=margin(pt)<threshold;dis=pt.argmax(-1)!=pa.argmax(-1)
    if rule=='never':return np.zeros(pt.shape[:-1],bool)
    if rule=='always':return np.ones(pt.shape[:-1],bool)
    if rule=='margin_low':return low
    if rule=='disagree':return dis
    if rule=='margin_low_disagree':return low&dis
    if rule=='margin_low_diverse':return low&div
    return low&dis&div
def candidates(level,pt,pa,div,rawt,y):
    result=[];idx=0
    grid=[('never',None,0.)]
    for rule in RULES:
        for quantile in ([None] if rule=='disagree' else QUANTILES):
            for w in WEIGHTS:grid.append((rule,quantile,w))
    # One no-audio fallback plus 39 gated rules, selected without outer labels.
    for rule,quantile,w in grid:
        threshold=float(np.quantile(margin(pt),quantile)) if quantile is not None else 0.
        mask=gate_mask(rule,pt,pa,div,threshold);p=(1-w*mask[...,None])*pt+(w*mask[...,None])*pa
        final=p if level=='participant' else agg(p)
        s=stat(y,final);result.append(dict(candidate=idx,rule=rule,quantile=quantile,audio_weight=w,threshold=threshold,audio_uses=int(mask.sum()),**s));idx+=1
    order=sorted(range(len(result)),key=lambda i:(-result[i]['correct'],-result[i]['macro_f1'],result[i]['audio_uses'],result[i]['audio_weight'],i))
    for rank,i in enumerate(order):result[i]['rank']=rank+1
    return result[order[0]],result
def select_late(pt,pa,y):
    rows=[]
    for i,w in enumerate([0.,.25,.5,.75]):rows.append(dict(weight=w,**stat(y,(1-w)*pt+w*pa)))
    best=max(rows,key=lambda s:(s['correct'],s['macro_f1'],-s['weight']))
    return best,rows
def main():
    global META,LOOKUP,ANSWER,NORMAL
    a.r.init();g=a.r.G;v,_=a.r.features(a.WIN);ANSWER=v[g['aidx']];NORMAL=v[g['nidx']]
    META=g['d'].drop_duplicates('participant_id').set_index('participant_id').sort_index();ids=META.index.tolist();old=META.index[META.cohort=='old20'].tolist();new=META.index[META.cohort=='new8'].tolist();LOOKUP={(pid,q):i for i,(pid,q) in enumerate(zip(g['who'],g['q']))}
    files=[a.r.OUT/'input_snapshot.csv',a.r.OUT/'energy_cache.npz',R/'20261019/comprehension_models/model_utils.py'];hashes={str(p.relative_to(R)):a.m.sha256(p) for p in files}
    dump(dict(scope=['old20_LOPO','all28_LOPO','old20_to_new8'],primary='participant gate after six-answer confidence aggregation',secondary='answer gate before participant aggregation; raw probabilities, separately tuned for participant accuracy',gate_rules=RULES,audio_weights=WEIGHTS,margin_quantiles=QUANTILES,diverse='at least 2 of 6 answer labels differ from dominant label (diversity >=1/3)',temperature_candidates=TEMPERATURES,calibration='individual text/audio temperatures minimizing participant NLL on training-only inner LOPO predictions; primary gate only',selection='accuracy then Macro-F1 then fewer audio uses then smaller audio weight then enumerated order',models='fixed LR C=.1 balanced L2, median imputer RobustScaler. text2 and audio3 trained separately; audio baseline relative + question median, fit train only',vad=a.WIN,warning='all28 already historically explored; no independent external confirmation. No audio-truth segmentation validation.',source_hashes=hashes),'protocol')
    rows=[];decisions=[];answerrows=[];choices=[];candidate_rows=[];calibration=[];family_decisions=[];nfits=0
    for scope,pop in [('old20_LOPO',old),('all28_LOPO',ids),('old20_to_new8',old)]:
        splits=[(old,new)] if scope=='old20_to_new8' else [([x for x in pop if x!=pid],[pid]) for pid in pop]
        for k,(train,test) in enumerate(splits):
            train=sorted(train);test=sorted(test);it,ia=inner(train);yy=truth(train);ipt=agg(it);ipa=agg(ia)
            tt,tl=calibrate(ipt,yy);ta,al=calibrate(ipa,yy);cpt=temp(ipt,tt);cpa=temp(ipa,ta);div=diversity(it)>=1/3-1e-12
            best,cr=candidates('participant',cpt,cpa,div,it,yy);best_ans,ar=candidates('answer',it,ia,div[:,None],it,yy);late,laterows=select_late(cpt,cpa,yy)
            heldout=','.join(test);tag=dict(scope=scope,heldout=heldout)
            for level,c,rank in [('participant',best,cr),('answer',best_ans,ar)]:
                choices.append(dict(**tag,level=level,temperature_text=tt if level=='participant' else 1.,temperature_audio=ta if level=='participant' else 1.,**c))
                candidate_rows.extend(dict(**tag,level=level,**r) for r in rank)
            calibration.append(dict(**tag,text_T=tt,audio_T=ta,text_nlls=json.dumps(tl),audio_nlls=json.dumps(al),late_audio_weight=late['weight']))
            ot,oa,oe=infer(train,test,early=True);pt=agg(ot);pa=agg(oa);pe=agg(oe);ct=temp(pt,tt);ca=temp(pa,ta);dv=diversity(ot)>=1/3-1e-12
            mask=gate_mask(best['rule'],ct,ca,dv,best['threshold']);w=best['audio_weight'];pg=(1-w*mask[:,None])*ct+w*mask[:,None]*ca
            amask=gate_mask(best_ans['rule'],ot,oa,dv[:,None],best_ans['threshold']);aw=best_ans['audio_weight'];ap=(1-aw*amask[:,:,None])*ot+aw*amask[:,:,None]*oa
            methods={'text':pt,'audio':pa,'early_fusion_reference':pe,'late_equal_raw':.5*pt+.5*pa,'late_equal_calibrated':.5*ct+.5*ca,'late_selected':(1-late['weight'])*ct+late['weight']*ca,'selective_participant':pg,'selective_answer':agg(ap)}
            # Prespecified rule families, not a post-hoc choice using outer accuracy.
            for family in RULES:
                eligible=[z for z in cr if z['rule'] in ['never',family]];fc=min(eligible,key=lambda z:z['rank'])
                fm=gate_mask(fc['rule'],ct,ca,dv,fc['threshold']);fw=fc['audio_weight'];fp=(1-fw*fm[:,None])*ct+fw*fm[:,None]*ca
                methods['family_'+family]=fp
                for j,pid in enumerate(test):family_decisions.append(dict(**tag,method='family_'+family,participant_id=pid,truth=META.loc[pid,'true_label'],rule=fc['rule'],threshold=fc['threshold'],quantile=fc['quantile'],text_margin=margin(ct[j]),audio_weight=float(fw if fm[j] else 0),audio_used=bool(fm[j] and fw>0),text_prediction=L[pt[j].argmax()],final_prediction=L[fp[j].argmax()]))
            for method,p in methods.items():
                for pid,pp in zip(test,p):rows.append(dict(scope=scope,method=method,participant_id=pid,cohort=META.loc[pid,'cohort'],truth=META.loc[pid,'true_label'],predicted=L[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2]))
            for j,pid in enumerate(test):
                decisions.append(dict(**tag,participant_id=pid,truth=META.loc[pid,'true_label'],text_prediction=L[pt[j].argmax()],audio_prediction=L[pa[j].argmax()],final_prediction=L[pg[j].argmax()],rule=best['rule'],threshold=best['threshold'],quantile=best['quantile'],text_margin=margin(ct[j]),text_margin_raw=margin(pt[j]),text_audio_disagree=pt[j].argmax()!=pa[j].argmax(),answer_diversity=float(diversity(ot[[j]])[0]),audio_used=bool(mask[j] and w>0),audio_weight=float(w if mask[j] else 0),temperature_text=tt,temperature_audio=ta,p_final_low=pg[j,0],p_final_mid=pg[j,1],p_final_high=pg[j,2],answer_gate_audio_count=int(amask[j].sum()) if aw>0 else 0,answer_gate_rule=best_ans['rule'],answer_gate_threshold=best_ans['threshold'],answer_gate_audio_weight=aw))
                for qi,qname in enumerate(QS):
                    answerrows.append(dict(scope=scope,participant_id=pid,question_id=qname,truth=META.loc[pid,'true_label'],rule=best_ans['rule'],threshold=best_ans['threshold'],margin_raw=margin(ot[j,qi]),audio_used=bool(amask[j,qi] and aw>0),audio_weight=float(aw if amask[j,qi] else 0),text_prediction=L[ot[j,qi].argmax()],audio_prediction=L[oa[j,qi].argmax()],final_prediction=L[ap[j,qi].argmax()],**{f'text_{z}':ot[j,qi,i] for i,z in enumerate(['low','mid','high'])},**{f'final_{z}':ap[j,qi,i] for i,z in enumerate(['low','mid','high'])}))
            if (k+1)%5==0 or len(splits)==1:log(f'{scope} {k+1}/{len(splits)}; participant rule {best["rule"]} w={w}, answer rule {best_ans["rule"]}')
    p=pd.DataFrame(rows);d=pd.DataFrame(decisions);ap=pd.DataFrame(answerrows);save(p,'participant_predictions');save(d,'participant_decisions');save(ap,'answer_decisions');save(choices,'selected_rules');save(candidate_rows,'inner_candidate_scores');save(calibration,'calibration_and_late_weights');save(family_decisions,'rule_family_decisions')
    metrics=[];paired=[];changes=[]
    for (scope,method),z in p.groupby(['scope','method'],sort=False):metrics.append(dict(scope=scope,method=method,**stat(z.truth,z.predicted.to_numpy())))
    for scope in p.scope.unique():
        text=p[(p.scope==scope)&(p.method=='text')].set_index('participant_id').sort_index()
        for method in [m for m in p.method.unique() if m!='text']:
            z=p[(p.scope==scope)&(p.method==method)].set_index('participant_id').reindex(text.index);delta=(z.predicted==z.truth).astype(int).to_numpy()-(text.predicted==text.truth).astype(int).to_numpy();rng=np.random.default_rng(20261105);ci=np.quantile(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1),[.025,.975]);up=int((delta>0).sum());down=int((delta<0).sum())
            paired.append(dict(scope=scope,method=method,improved=up,worsened=down,delta=delta.mean(),ci_low=ci[0],ci_high=ci[1],mcnemar_p=binomtest(up,up+down,.5).pvalue if up+down else 1.))
            for pid,dd in zip(text.index,delta):changes.append(dict(scope=scope,method=method,participant_id=pid,truth=text.loc[pid,'truth'],before=text.loc[pid,'predicted'],after=z.loc[pid,'predicted'],change=int(dd)))
    save(metrics,'participant_metrics');save(paired,'paired_comparisons');save(changes,'participant_changes')
    ratings=pd.read_csv(R/'20261023/oral_answer_content_audit/content_ratings_168.csv');ap=ap.merge(ratings[['participant_id','question_id','content_label','review']],on=['participant_id','question_id'],validate='many_to_one');save(ap,'answer_decisions_with_content');ams=[]
    for scope,z in ap.groupby('scope',sort=False):
        for target in ['truth','content_label']:
            for method,col in [('text','text_prediction'),('selective_answer','final_prediction')]:ams.append(dict(scope=scope,target=target,method=method,**stat(z[target],z[col].to_numpy())))
    save(ams,'answer_metrics');joblib.dump(CACHE,O/'inner_probability_cache.joblib',compress=3)
    # Confirm fixed references, probability output and no-audio behavior.
    mm=pd.DataFrame(metrics)
    for scope,method,count in [('old20_LOPO','text',9),('all28_LOPO','text',14),('old20_to_new8','text',6),('all28_LOPO','early_fusion_reference',23),('old20_to_new8','early_fusion_reference',4)]:assert int(mm[(mm.scope==scope)&(mm.method==method)].correct.iloc[0])==count
    off=d[~d.audio_used];assert (off.text_prediction==off.final_prediction).all()
    offa=ap[~ap.audio_used];assert (offa.text_prediction==offa.final_prediction).all()
    assert all(a.m.sha256(R/p)==h for p,h in hashes.items())
    dump(dict(seconds=time.monotonic()-START,source_hashes_unchanged=True,all_outer_participants_excluded_from_training_and_selection=True,text_reference_counts=[9,14,6],early_reference_counts=[23,4],no_audio_preserves_text_argmax=True,external_calls=False),'validation')
    log('DONE');print(mm.to_string(index=False));print(d.groupby(['scope','rule']).agg(n=('participant_id','size'),audio_uses=('audio_used','sum')).to_string())
if __name__=='__main__':main()
