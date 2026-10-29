"""Local-only, fixed-model diagnostics. No source edits or new human labels.
Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ./rakuten-env/bin/python 20261029/six_step_diagnostics/analyze.py
"""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import sys,json,itertools,time,importlib.util
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,mannwhitneyu,binomtest
from sklearn.metrics import confusion_matrix,f1_score
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);x=importlib.util.module_from_spec(s);s.loader.exec_module(x);return x
r=module('previous_search',ROOT/'20261028/extended_vad_search/run.py');m=r.m
BASE=dict(zip(r.PARAMS,[.35,30.,0.,.15,.1]))
WIN=dict(zip(r.PARAMS,[.425,25.,1.,.2,.08]))
def save(df,name):df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
def log(s):print(time.strftime('%H:%M:%S'),s,flush=True)
def metrics(y,p):
    cm=confusion_matrix(y,p,labels=m.LABELS)
    return dict(n=len(y),correct=int(np.trace(cm)),accuracy=float(np.trace(cm)/len(y)),macro_f1=float(f1_score(y,p,labels=m.LABELS,average='macro',zero_division=0)),middle_recall=float(cm[1,1]/max(1,cm[1].sum())),cm=json.dumps(cm.tolist()))
def summarize(p):
    rows=[]
    for key,z in p.groupby(['condition','evaluation','mode'],sort=False):
        rows.append(dict(zip(['condition','evaluation','mode'],key),**metrics(z.truth,z.predicted)))
        if key[1]=='all28_LOPO':
            for cohort,g in z.groupby('cohort'):
                rows.append(dict(condition=key[0],evaluation='all28_subgroup_'+cohort,mode=key[2],**metrics(g.truth,g.predicted)))
    return pd.DataFrame(rows)
def probrow(condition,ev,mode,i,p,y):
    d=r.G['d'].iloc[i]
    return dict(condition=condition,evaluation=ev,mode=mode,participant_id=d.participant_id,question_id=d.question_id,cohort=d.cohort,truth=y,predicted=m.LABELS[np.argmax(p)],p_low=p[0],p_mid=p[1],p_high=p[2])
def aggregate_answers(a,method='weighted',omit=None):
    rows=[]
    for _,z in a.groupby(['condition','evaluation','mode','participant_id'],sort=False):
        if omit is not None:z=z[z.question_id!=omit]
        p=z[['p_low','p_mid','p_high']].to_numpy();s=np.sort(p,axis=1);w=np.maximum(s[:,-1]-s[:,-2],.05)
        if method=='mean':w=np.ones(len(p))
        if method=='capped':w=np.minimum(w,.2)
        if method=='median':pp=np.median(p,axis=0);pp/=pp.sum()
        else:pp=np.average(p,axis=0,weights=w)
        row=z.iloc[0].to_dict();row.pop('question_id');row.update(predicted=m.LABELS[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2],max_answer_weight=float((w/w.sum()).max()),effective_answers=float(w.sum()**2/(w@w)),margin=float(np.sort(pp)[-1]-np.sort(pp)[-2]))
        rows.append(row)
    return pd.DataFrame(rows)
def infer(v,name,normal=None,correction='relative',floor_factor=.1,labels=None,modes=('text','audio','fusion')):
    G=r.G;x0=v[G['aidx']];n=v[G['nidx']] if normal is None else normal;y=G['y'] if labels is None else labels
    rows=[]
    for ev,tr,te,groups in G['folds']:
        assert not set(G['who'][tr])&set(G['who'][te])
        floors=np.maximum(np.median(abs(n[tr]),axis=0)*floor_factor,.001)
        x=(x0-n)/(abs(n)+floors) if correction=='relative' else x0-n if correction=='difference' else x0.copy()
        for q in np.unique(G['q']):x[G['q']==q]-=np.median(x[tr[G['q'][tr]==q]],axis=0)
        for mode in modes:
            xx=G['text'] if mode=='text' else x if mode=='audio' else np.c_[G['text'],x]
            clf=m.classifier().fit(xx[tr],y[tr]);p=m.probabilities(clf,xx[te])
            rows.extend(probrow(name,ev,mode,int(i),pp,y[i]) for i,pp in zip(te,p))
    a=pd.DataFrame(rows);return a,aggregate_answers(a)
def grid_job(c):return r.evaluate(c)
def stage1():
    cfg=[]
    for bits in itertools.product([0,1],repeat=5):
        cfg.append(dict(zip(r.PARAMS,[WIN[k] if b else BASE[k] for k,b in zip(r.PARAMS,bits)]),setting='factor_'+''.join(map(str,bits)),family='factorial'))
    # A finite diagnostic neighborhood fixed before evaluating: 3^5 settings.
    for i,vals in enumerate(itertools.product([.4,.425,.45],[22.5,25,27.5],[.75,1,1.25],[.18,.2,.22],[.07,.08,.09])):
        cfg.append(dict(zip(r.PARAMS,vals),setting=f'near_{i:03}',family='neighborhood'))
    save(pd.DataFrame(cfg),'01_planned_conditions')
    cache=OUT/'grid_results';cache.mkdir(exist_ok=True)
    todo=[c for c in cfg if not (cache/(c['setting']+'.json')).exists()]
    with ProcessPoolExecutor(max_workers=2,initializer=r.init) as pool:
        for i,res in enumerate(pool.map(grid_job,todo),1):
            (cache/(res['config']['setting']+'.json')).write_text(json.dumps(res,ensure_ascii=False))
            if i%20==0 or i==len(todo):log(f'1/6 parameter combinations {i}/{len(todo)}')
    rows=[]
    for c in cfg:
        z=json.loads((cache/(c['setting']+'.json')).read_text())
        for s in z.get('summary',[]):rows.append(dict(**c,**s))
    table=pd.DataFrame(rows);save(table.drop(columns='cm'),'01_parameter_metrics')
    effects=[]
    for ev in r.EVALS:
        z=table[(table.family=='factorial')&(table.evaluation==ev)&(table['mode']=='fusion')].set_index('setting')
        for j,k in enumerate(r.PARAMS):
            diffs=[]
            for bits in itertools.product([0,1],repeat=5):
                if bits[j]:continue
                bb=list(bits);bb[j]=1
                diffs.append(int(z.loc['factor_'+''.join(map(str,bb)),'correct'])-int(z.loc['factor_'+''.join(map(str,bits)),'correct']))
            effects.append(dict(evaluation=ev,parameter=k,mean_correct_change=np.mean(diffs),minimum=min(diffs),maximum=max(diffs),positive=sum(x>0 for x in diffs),negative=sum(x<0 for x in diffs),contexts=16))
    save(pd.DataFrame(effects),'01_factor_effects')
def sliced_baselines():
    G=r.G;qc=pd.read_csv(r.OUT/'source_hashes_private.csv');out={};records=[]
    for part in ['first_half','second_half']:
        normal={}
        for ni in sorted(set(G['nidx'])):
            y,_=r.librosa.load(qc.iloc[ni].path,sr=16000,mono=True);mid=len(y)//2;y=y[:mid] if part=='first_half' else y[mid:]
            db=20*np.log10(r.librosa.feature.rms(y=y,frame_length=512,hop_length=160,center=True)[0]+1e-10)
            # Use the original extraction implementation on temporary in-memory cache, not altered files.
            keep={k:G[k] for k in ['db','qlo','qhi','peaks']}
            G.update(db=[db],qlo=np.array([np.percentile(db,10)]),qhi=np.array([np.percentile(db,90)]),peaks=np.array([db.max()]))
            v,q=r.features(WIN);G.update(keep)
            if v is None:raise ValueError(f'No activity in baseline {ni} {part}; do not drop participant')
            normal[ni]=v[0]
            pid=G['who'][np.flatnonzero(G['nidx']==ni)[0]]
            records.append(dict(participant_id=pid,part=part,duration=len(y)/16000,**dict(zip(r.F,v[0]))))
        out[part]=np.array([normal[i] for i in G['nidx']])
    save(pd.DataFrame(records),'02_baseline_segment_features');return out
def stage2(vb,vw):
    rows=[];answers=[]
    configs=[('winner',vw,None,'relative',.1),('default',vb,None,'relative',.1),('no_baseline',vw,None,'none',.1),('simple_difference',vw,None,'difference',.1),('floor_005',vw,None,'relative',.05),('floor_020',vw,None,'relative',.2),('answer_win_baseline_default',vw,vb[r.G['nidx']],'relative',.1),('answer_default_baseline_win',vb,vw[r.G['nidx']],'relative',.1)]
    for name,n in sliced_baselines().items():
        configs.append((name,vw,n,'relative',.1))
        nn=n.copy();nn[:,0]=vw[r.G['nidx'],0];configs.append((name+'_full_onset',vw,nn,'relative',.1))
    for name,v,n,c,f in configs:
        a,p=infer(v,name,n,c,f);rows.append(p);answers.append(a);log('2/6 '+name)
    p=pd.concat(rows,ignore_index=True);a=pd.concat(answers,ignore_index=True)
    save(p,'02_predictions');save(summarize(p),'02_metrics');save(a,'02_answer_probabilities')
    # Independent substitution of each feature's measurement, on both answer and baseline.
    rows=[]
    for bits in itertools.product([0,1],repeat=3):
        v=vb.copy()
        for j,b in enumerate(bits):
            if b:v[:,j]=vw[:,j]
        _,pp=infer(v,'features_'+''.join(map(str,bits)),modes=('fusion',));rows.append(pp)
    ff=pd.concat(rows,ignore_index=True);save(ff,'02_feature_swap_predictions');save(summarize(ff),'02_feature_swap_metrics')
    return a,p
def stage3(a,p):
    core=a[a.condition.isin(['default','winner'])];rows=[]
    for method in ['weighted','mean','median','capped']:
        pp=aggregate_answers(core,method);pp.condition=pp.condition+'_'+method;rows.append(pp)
    for q in sorted(core.question_id.unique()):
        pp=aggregate_answers(core,omit=q);pp.condition=pp.condition+'_omit_'+q;rows.append(pp)
    ag=pd.concat(rows,ignore_index=True);save(ag,'03_aggregation_predictions');save(summarize(ag),'03_aggregation_metrics')
    changes=[]
    for ev in r.EVALS:
        z=p[(p.evaluation==ev)&(p['mode']=='fusion')&p.condition.isin(['default','winner'])]
        old=z[z.condition=='default'].set_index('participant_id');new=z[z.condition=='winner'].set_index('participant_id')
        for pid,b in new.iterrows():
            aa=old.loc[pid];om=ag[(ag.participant_id==pid)&(ag.evaluation==ev)&(ag['mode']=='fusion')&ag.condition.str.startswith('winner_omit')]
            changes.append(dict(evaluation=ev,participant_id=pid,cohort=b.cohort,truth=b.truth,default=aa.predicted,winner=b.predicted,improved=aa.predicted!=aa.truth and b.predicted==b.truth,worsened=aa.predicted==aa.truth and b.predicted!=b.truth,margin=b.margin,max_answer_weight=b.max_answer_weight,effective_answers=b.effective_answers,omission_flips=int((om.predicted!=b.predicted).sum()),omission_correct=int((om.predicted==b.truth).sum())))
    save(pd.DataFrame(changes),'03_participant_changes')
def stage4(vb,vw,p):
    G=r.G;d=G['d'][['participant_id','question_id','cohort','true_label']].copy()
    scores=pd.read_csv(ROOT/'20261028/cohort_audit/participant_features.csv').set_index('participant_id').test_score
    d['score']=d.participant_id.map(scores)
    flags=pd.read_csv(ROOT/'20261022/evidence_based_improvement/nonanswer_exclusion_flags.csv')
    d=d.merge(flags[['participant_id','question_id','strict_noanswer']],on=['participant_id','question_id'],validate='one_to_one')
    qc=pd.read_csv(r.OUT/'source_hashes_private.csv');d['duration']=qc.iloc[G['aidx']].duration.to_numpy()
    n=vw[G['nidx']];floors=np.maximum(np.median(abs(n),axis=0)*.1,.001)
    for j,f in enumerate(r.F):
        d[f]=vw[G['aidx'],j];d['normal_'+f]=n[:,j];d['relative_'+f]=(d[f]-n[:,j])/(abs(n[:,j])+floors[j]);d['change_'+f]=vw[G['aidx'],j]-vb[G['aidx'],j]
    # Relative values here descriptive only; evaluation uses training-only floors.
    save(d,'04_answer_descriptives');pt=d.groupby(['participant_id','cohort','true_label','score']).mean(numeric_only=True).reset_index();save(pt,'04_participant_descriptives')
    rows=[];cols=['duration','strict_noanswer',*r.F,*['normal_'+f for f in r.F],*['relative_'+f for f in r.F]]
    for scope,z in [('all',pt),('score28to52',pt[pt.score.between(28,52)]),('low',pt[pt.true_label=='低']),('middle',pt[pt.true_label=='中'])]:
        for f in cols:
            old=z[z.cohort=='old20'][f].to_numpy();new=z[z.cohort=='new8'][f].to_numpy();u,pv=mannwhitneyu(new,old,alternative='two-sided')
            rows.append(dict(scope=scope,feature=f,n_old=len(old),n_new=len(new),median_old=np.median(old),median_new=np.median(new),cliffs_delta=2*u/(len(old)*len(new))-1,p=pv))
    tab=pd.DataFrame(rows);ix=np.argsort(tab.p.to_numpy());q=np.minimum.accumulate((tab.p.to_numpy()[ix]*len(tab)/np.arange(1,len(tab)+1))[::-1])[::-1].clip(0,1);tab.loc[ix,'bh_q']=q;save(tab,'04_cohort_comparisons')
    save(d.groupby(['cohort','question_id']).mean(numeric_only=True).reset_index(),'04_question_descriptives')
    # Same heldout new participant: train old20 versus old20 + other seven new participants.
    a=p[(p.condition=='winner')&(p.evaluation=='old20_to_new8')];b=p[(p.condition=='winner')&(p.evaluation=='all28_LOPO')&(p.cohort=='new8')]
    z=a.merge(b,on=['participant_id','mode'],suffixes=('_oldtrain','_mixedtrain'));save(z,'04_new8_training_composition')
def stage5(core,vw):
    variants=[('min006',dict(WIN,min_speech_seconds=.06)),('min010',dict(WIN,min_speech_seconds=.10)),('gap018',dict(WIN,gap_seconds=.18)),('gap022',dict(WIN,gap_seconds=.22)),('shift075',dict(WIN,shift_db=.75)),('shift125',dict(WIN,shift_db=1.25))]
    aa=[core[(core.condition=='winner')&core['mode'].isin(['audio','fusion'])]]
    for name,c in variants:
        v,_=r.features(c);a,_=infer(v,name,modes=('audio','fusion'));aa.append(a);log('5/6 stability '+name)
    allp=pd.concat(aa,ignore_index=True);save(allp,'05_ensemble_members')
    rows=[];reliability=[]
    for (ev,pid,q),z in allp.groupby(['evaluation','participant_id','question_id']):
        text=core[(core.condition=='winner')&(core.evaluation==ev)&(core.participant_id==pid)&(core.question_id==q)&(core['mode']=='text')].iloc[0]
        tp=text[['p_low','p_mid','p_high']].to_numpy(float)
        au=z[z['mode']=='audio'][['p_low','p_mid','p_high']].to_numpy();fu=z[z['mode']=='fusion'][['p_low','p_mid','p_high']].to_numpy()
        center=z[(z.condition=='winner')&(z['mode']=='audio')][['p_low','p_mid','p_high']].to_numpy()[0]
        agreement=float(np.mean(au.argmax(1)==center.argmax()));disp=float(np.mean(np.linalg.norm(au-au.mean(0),axis=1)))
        # Fixed gate, no participant truth or correctness consulted: audio <=50%.
        w=.5*max(0,(agreement-1/3)/(2/3))
        outputs={'equal_late':.5*tp+.5*center,'stability_gate':(1-w)*tp+w*center,'ensemble_audio':au.mean(0),'ensemble_early':fu.mean(0),'ensemble_late':.5*tp+.5*au.mean(0)}
        for name,pp in outputs.items():
            row=text.to_dict();row.update(condition=name,mode='fusion' if name!='ensemble_audio' else 'audio',predicted=m.LABELS[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2]);rows.append(row)
        reliability.append(dict(evaluation=ev,participant_id=pid,question_id=q,agreement=agreement,probability_dispersion=disp,audio_weight=w))
    a=pd.DataFrame(rows);p=aggregate_answers(a);save(a,'05_answer_probabilities');save(p,'05_predictions');save(summarize(p),'05_metrics');save(pd.DataFrame(reliability),'05_reliability')
def stage6(vw):
    paper=module('paper_labels',ROOT/'20261023/oral_answer_paper_proxy/evaluate.py');records,disc=paper.load_paper()
    items=pd.DataFrame([dict(participant_id=z['participant_id'],**{f'q{k}':v for k,v in z['items'].items()}) for z in records]).set_index('participant_id')
    scores=pd.read_csv(ROOT/'20261028/cohort_audit/participant_features.csv').set_index('participant_id').test_score
    rows=[]
    for cohort,ids in [('old20',r.G['old']),('new8',sorted(set(r.G['ids'])-set(r.G['old']))),('all28',r.G['ids'])]:
        z=items.loc[ids].to_numpy();total=z.sum(1);var=total.var(ddof=1);alpha=25/24*(1-z.var(axis=0,ddof=1).sum()/var)
        for j in range(25):
            other=total-z[:,j];cor=float(np.corrcoef(z[:,j],other)[0,1]) if z[:,j].std()>0 and other.std()>0 else np.nan
            rows.append(dict(cohort=cohort,n=len(ids),item=j+1,correct_rate=z[:,j].mean(),corrected_item_total_r=cor,kr20_unbiased_equivalent=alpha))
    save(pd.DataFrame(rows),'06_item_statistics')
    (OUT/'06_score_discrepancies.json').write_text(json.dumps(disc,ensure_ascii=False,indent=2))
    # Cutoffs 36/56 reproduce existing score-CSV classes, used only as a sensitivity reference.
    yscore=r.G['d'].participant_id.map(scores).to_numpy();ref=np.where(yscore<36,'低',np.where(yscore<56,'中','高'))
    assert np.array_equal(ref,r.G['y']), 'Reference cutoffs do not reproduce current labels'
    result=[];labelrows=[]
    for low,high in itertools.product([32,36,40],[52,56,60]):
        y=np.where(yscore<low,'低',np.where(yscore<high,'中','高'))
        _,p=infer(vw,f'cut_{low}_{high}',labels=y);result.append(p)
        for pid in r.G['ids']:
            i=np.flatnonzero(r.G['who']==pid)[0];labelrows.append(dict(condition=f'cut_{low}_{high}',participant_id=pid,score=yscore[i],original=r.G['y'][i],sensitivity=y[i]))
        log(f'6/6 label sensitivity {low}/{high}')
    pp=pd.concat(result,ignore_index=True);save(pp,'06_boundary_predictions');save(summarize(pp),'06_boundary_metrics');save(pd.DataFrame(labelrows),'06_boundary_labels')
def comparisons():
    p=pd.read_csv(OUT/'02_predictions.csv');rng=np.random.default_rng(20261029);rows=[]
    for ev in r.EVALS:
        for ca,ma,cb,mb in [('default','fusion','winner','fusion'),('winner','text','winner','fusion')]:
            a=p[(p.condition==ca)&(p['mode']==ma)&(p.evaluation==ev)].set_index('participant_id').sort_index();b=p[(p.condition==cb)&(p['mode']==mb)&(p.evaluation==ev)].set_index('participant_id').reindex(a.index)
            delta=(b.truth==b.predicted).astype(int).to_numpy()-(a.truth==a.predicted).astype(int).to_numpy();boot=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
            up=int((delta>0).sum());down=int((delta<0).sum());ci=np.quantile(boot,[.025,.975]);rows.append(dict(evaluation=ev,comparison=ca+'_'+ma+' -> '+cb+'_'+mb,improved=up,worsened=down,delta=delta.mean(),ci_low=ci[0],ci_high=ci[1],mcnemar_exact_p=binomtest(up,up+down,.5).pvalue if up+down else 1))
    save(pd.DataFrame(rows),'paired_comparisons_exploratory')
def main():
    started=time.time();r.init()
    inputs=[Path(__file__),r.OUT/'input_snapshot.csv',r.OUT/'energy_cache.npz',ROOT/'score.csv',ROOT/'テスト採点.xlsx',ROOT/'20261019/comprehension_models/input_audio/score.csv']
    hashes={str(p):m.sha256(p) for p in inputs};(OUT/'protocol.json').write_text(json.dumps(dict(parameters_default=BASE,parameters_winner=WIN,primary='participant; old20 LOPO, all28 LOPO, old20 -> new8',model='fixed LR C=.1 balanced L2; fit preprocessing only on training; no threshold selection on heldout within new experiments',warning='All diagnostics exploratory, including additional8 already inspected. No verified human VAD labels; no global optimum claim.',inputs=hashes),ensure_ascii=False,indent=2))
    vb,_=r.features(BASE);vw,_=r.features(WIN)
    assert np.allclose(vb[r.G['aidx']],r.G['d'][r.F])
    stage1()
    a,p=stage2(vb,vw)
    z=summarize(p);assert int(z[(z.condition=='winner')&(z.evaluation=='all28_LOPO')&(z['mode']=='fusion')].correct.iloc[0])==23
    assert int(z[(z.condition=='winner')&(z.evaluation=='old20_to_new8')&(z['mode']=='fusion')].correct.iloc[0])==4
    stage3(a,p);log('3/6 aggregation complete');stage4(vb,vw,p);log('4/6 cohort analysis complete');stage5(a,vw);stage6(vw);comparisons()
    assert all(m.sha256(Path(p))==h for p,h in hashes.items())
    (OUT/'completed.json').write_text(json.dumps(dict(seconds=time.time()-started,source_hashes_unchanged=True,external_network_used=False,old_results_modified=False,versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__)),ensure_ascii=False,indent=2));log('ALL SIX STAGES COMPLETE')
if __name__=='__main__':main()
