"""Acoustic, attribution, VAD, and error diagnostics for the fixed protocol."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
import argparse
import time
import shutil

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata, t as student
from run_primary import (HERE,PREV,D,IDS,S,Y,N,PS,COHORT,LABEL,PROB,SEED,FEATURES,COL,LOPO_TR,T,
                         csv,js,read,require,metric,m_rows,prep,fit,predict,bh,exact_shapley)
import run_audio as old_audio
from lopo32_evaluate import aggregate

FEATURE_JA=dict(zip(FEATURES,('文章難易度','専門語彙難易度','発声待ち時間','平均連続発話時間','内部発話割合')))

def vad_one(c):
    v,qc=old_audio.R.features(c)
    if v is None:return dict(setting=c['setting'],valid=False,invalid_recording=qc['invalid_recording'])
    idx=np.vstack([old_audio.OLD_INDEX,old_audio.NEW_INDEX]); a,n=v[idx[:,0]],v[idx[:,1]]
    z=[]
    for i,tr in enumerate(LOPO_TR):
        x,_,_=prep(tr,a,n)
        cols=COL['joint5']
        z.append(predict(fit(x,tr,cols),x,i,cols)[0])
    return dict(setting=c['setting'],valid=True,joint_correct=int(sum(np.array(z).argmax(1)==Y)),
                joint_mid_correct=int(sum((np.array(z).argmax(1)==Y)&(Y==1))))

def vad():
    config,_=old_audio.vad_input()
    prev=pd.read_csv(PREV/'tables/vad243_a_vs_audio3.csv')
    assert len(prev)==243 and prev.setting.is_unique
    rows=[]
    with ProcessPoolExecutor(8,mp_context=get_context('fork')) as pool:
        for i,r in enumerate(pool.map(vad_one,prev.to_dict('records'),chunksize=3),1):
            rows.append(r)
            if i%60==0:print('VAD',i,flush=True)
    both=prev.merge(pd.DataFrame(rows),on='setting',suffixes=('_saved','_current'),validate='one_to_one')
    assert (both.valid_saved==both.valid_current).all()
    fixed=both[np.logical_and.reduce([np.isclose(both[k],v) for k,v in config.items()])]
    assert len(fixed)==1 and fixed.ref_correct.iloc[0]==25 and fixed.joint_correct.iloc[0]==24
    t=read('fixed32_predictions.csv'); c=t[t.model=='text2']; k=int(sum(c.truth==c.pred))
    both['text_correct']=k
    both['audio_gain_vs_text']=both.ref_correct-k
    both['joint_gain_vs_text']=both.joint_correct-k
    csv('vad243_shared_reference.csv',both)
    rec=[]
    for model,key in [('audio3','ref_correct'),('joint5','joint_correct')]:
        y=both.query('valid_current')[key]
        rec.append(dict(model=model,valid=len(y),above=int(sum(y>k)),ties=int(sum(y==k)),below=int(sum(y<k)),min_correct=y.min(),max_correct=y.max(),text_correct=k))
    csv('vad243_vs_text_summary.csv',rec)

def features():
    p=pd.read_csv(PREV/'tables/oof_corrected_features.csv')
    x=D[['participant_id','question_id',*FEATURES[:2]]].merge(p[['participant_id','question_id',*FEATURES[2:]]],on=['participant_id','question_id'],validate='one_to_one')
    assert len(x)==192 and tuple(x.participant_id.unique())==tuple(IDS)
    counts=x[list(FEATURES)].notna().sum()
    assert counts.eq(192).all(),counts
    g=x.groupby('participant_id',sort=False)[list(FEATURES)].mean().loc[IDS]
    csv('feature_means32.csv',g.assign(score=S,truth=LABEL[Y],cohort=COHORT).reset_index())
    for tag,table in [('answers',x[list(FEATURES)]),('people',g)]:
        csv(f'correlation_{tag}.csv',table.corr(method='spearman').rename_axis('feature').reset_index())
    z=pd.read_csv(PREV/'tables/class_cliff_delta.csv')
    z=z.drop(columns=['q']).assign(source='reused_candidate_A_feature_data')
    rng=np.random.default_rng(SEED+5);more=[]
    for name in [*FEATURES[:2],FEATURES[4]]:
        v=g[name].to_numpy()
        for a,b in combinations(range(3),2):
            f=v[Y==a];h=v[Y==b]
            f0=f[rng.integers(len(f),size=(10000,len(f)))];h0=h[rng.integers(len(h),size=(10000,len(h)))]
            ci=np.quantile(np.sign(h0[:,:,None]-f0[:,None,:]).mean((1,2)),[.025,.975])
            more.append(dict(variable='written_class',feature=name,group1=LABEL[a],group2=LABEL[b],n1=len(f),n2=len(h),
                             median1=np.median(f),median2=np.median(h),cliff_delta=np.sign(h[:,None]-f[None,:]).mean(),ci_low=ci[0],ci_high=ci[1],
                             p=mannwhitneyu(f,h,alternative='two-sided',method='asymptotic').pvalue,seed=SEED+5,source='current'))
    res=pd.concat([z,pd.DataFrame(more)],ignore_index=True)
    for r in z.itertuples():
        f=g[r.feature].to_numpy()[Y==list(LABEL).index(r.group1)];h=g[r.feature].to_numpy()[Y==list(LABEL).index(r.group2)]
        assert np.isclose(np.sign(h[:,None]-f[None,:]).mean(),r.cliff_delta)
    res['q']=bh(res.p);res['feature_ja']=res.feature.map(FEATURE_JA)
    csv('cliff_delta_all_five.csv',res.set_index('feature').loc[list(FEATURES)].reset_index())
    # Rank the variables within each resampled dataset, then residualize simultaneously.
    a=g.to_numpy()
    cols=np.c_[a[:,2:],S,a[:,:2]]
    def partial(arr):
        x=rankdata(arr,method='average',axis=-2)
        controls=np.concatenate([np.ones(x.shape[:-1]+(1,)),x[...,4:]],axis=-1)
        residual=x[...,:4]-controls@(np.linalg.pinv(controls)@x[...,:4])
        audio=residual[...,:3];target=residual[...,3]
        return (audio*target[...,None]).sum(axis=-2)/(np.linalg.norm(audio,axis=-2)*np.linalg.norm(target,axis=-1)[...,None])
    now=partial(cols)
    repl=np.random.default_rng(SEED+6).integers(N,size=(10000,N))
    bootstrap=partial(cols[repl])
    l,h=np.nanquantile(bootstrap,[.025,.975],axis=0)
    df=N-2-2; prob=2*student.sf(abs(now)*np.sqrt(df/(1-now*now)),df=df)
    row=pd.DataFrame(dict(feature=FEATURES[2:],rho_partial=now,ci_low=l,ci_high=h,n=N,p_approx=prob,q=bh(prob),bootstrap_seed=SEED+6))
    score=g.assign(score=S).corr(method='spearman').score
    row['rho_unadjusted']=row.feature.map(score)
    csv('partial_spearman.csv',row)

def count_records_cases():
    p=read('fixed32_predictions.csv')
    a=p.pivot(index='participant_id',columns='model',values='pred').loc[IDS,COL.keys()]
    s=read('fixed32_answer_predictions.csv')
    audio_people=[]; joint_people=[]; details=[]; add=[]
    for i,pid in enumerate(IDS):
        truth=Y[i]; t,h,j=(int(a.loc[pid,k]) for k in COL)
        group=[]
        if (t==truth)!=(h==truth):
            group.append(('text_vs_audio','audio3',truth,t if h==truth else h))
        if j!=h:
            group.append(('audio_vs_joint','joint5',j,h))
        if not group:continue
        xx,_,_=prep(LOPO_TR[i])
        for key,m,focus,rival in group:
            cols=COL[m]; mod=fit(xx,LOPO_TR[i],cols); x=xx[i][:,cols]
            p0,q0,w=predict(mod,xx,i,cols)
            ref=s[(s.participant_id==pid)&(s.model==m)].sort_values('question_id')
            np.testing.assert_allclose(np.c_[q0,w],ref[PROB+['weight']].to_numpy(),atol=1e-10,rtol=0)
            phi,b=exact_shapley(mod,x,w,focus,rival)
            common=dict(comparison=key,participant_id=pid,model=m,cohort=COHORT[i],score=S[i],truth=LABEL[truth],
                        text_prediction=LABEL[t],audio_prediction=LABEL[h],joint_prediction=LABEL[j],reference_target=LABEL[focus],reference_rival=LABEL[rival])
            for k in range(6):
                for u,c in enumerate(cols):
                    details.append(dict(**common,question_id=f'q{k+1}',feature=FEATURES[c],feature_ja=FEATURE_JA[FEATURES[c]],
                                        shapley=phi[k,u],weight=w[k],baseline_margin=b[k],answer_target_probability=q0[k,focus],answer_rival_probability=q0[k,rival]))
            jpos,ipos=np.unravel_index(phi.argmax(),phi.shape)
            jneg,ineg=np.unravel_index(phi.argmin(),phi.shape)
            row=dict(**common,reference_gap=p0[focus]-p0[rival],all_median_gap=b.sum(),equal_weight_prediction=LABEL[q0.mean(0).argmax()],
                     strongest_positive=f'q{jpos+1} {FEATURES[cols[ipos]]}',strongest_positive_shapley=phi[jpos,ipos],strongest_positive_weight=w[jpos],
                     strongest_negative=f'q{jneg+1} {FEATURES[cols[ineg]]}',strongest_negative_shapley=phi[jneg,ineg],strongest_negative_weight=w[jneg],
                     **{FEATURES[c]+'_contribution':phi[:,k].sum() for k,c in enumerate(cols)})
            if key=='text_vs_audio':
                row['comparison_outcome']='audio_only_correct' if h==truth else 'text_only_correct'
                jc,kc=(jpos,ipos) if h==truth else (jneg,ineg)
                alt=x.copy(); alt[jc,kc]=0.
                npred=mod.predict_proba(alt); pp=w@npred; changed=aggregate(npred)[0]
                row.update(single_cell=f'q{jc+1} {FEATURES[cols[kc]]}',held_weights_replacement=LABEL[pp.argmax()],replacement_gap=pp[focus]-pp[rival],
                           refit_weights_replacement=LABEL[changed.argmax()])
                audio_people.append(row)
            else:
                xc=x.copy();xc[:,:2]=0.;n0=mod.predict_proba(xc); new0=w@n0; calc=aggregate(n0)[0]
                row.update(text_sum=phi[:,:2].sum(),held_weights_no_text=LABEL[new0.argmax()],held_weights_no_text_gap=new0[focus]-new0[rival],
                           reweighted_no_text=LABEL[calc.argmax()],reweighted_no_text_gap=calc[focus]-calc[rival],
                           resulting_correctness='improved' if j==truth else 'worsened' if h==truth else 'both_wrong')
                joint_people.append(row)
    csv('audio_text_discordant_cases.csv',audio_people);csv('joint_audio_different_predictions.csv',joint_people);csv('shapley_discordant_answers.csv',details)

def quantity():
    smaller=pd.read_csv(PREV/'tables/duration_activity_chars.csv').query('question_id!="normal"')
    g=D[['participant_id','question_id',*FEATURES[:2]]].merge(smaller,on=['participant_id','question_id'],validate='one_to_one')
    assert len(g)==192
    result=[]
    for name in ['duration','activity','asr_chars']:
        val=g[[*FEATURES[:2],name]].to_numpy()
        for i,tr in enumerate(LOPO_TR):
            x,_,_=prep(tr,extra=val); cols=(0,1,2)
            p=predict(fit(x,tr,cols),x,i,cols)[0]
            result.append(dict(model='text_plus_'+name,participant_id=IDS[i],truth=Y[i],pred=p.argmax(),score=S[i],cohort=COHORT[i],**dict(zip(PROB,p))))
    d=pd.DataFrame(result)
    csv('quantity_plus_text_predictions.csv',d)
    rows,_=m_rows(d,'quantity_plus_text'); csv('quantity_plus_text_metrics.csv',rows)
    ref=pd.read_csv(PREV/'tables/quantity_single_feature.csv').query('kind=="raw"')
    vals=pd.DataFrame(rows)[['model','correct','mid_correct','macro_f1']].assign(comparison='text2_plus_quantity')
    old=ref[['model','correct','mid_correct','macro_f1']].assign(comparison='quantity_alone__reused')
    csv('quantity_comparison.csv',pd.concat([old,vals],ignore_index=True))

def middle():
    ppl=read('fixed32_predictions.csv').query('truth==1')
    a=read('fixed32_answer_predictions.csv').query('truth==1')
    rows=[]
    for r in ppl.itertuples():
        q=a[(a.participant_id==r.participant_id)&(a.model==r.model)].sort_values('question_id'); assert len(q)==6
        p=np.array([r.p_low,r.p_mid,r.p_high])
        eq=q[PROB].mean().to_numpy(); gap=p.max()-p[1]
        typ=('correct' if r.pred==1 else '2_weighting' if eq.argmax()==1 else '1_close_to_mid' if gap<=.05 else '3_mid_not_supported')
        ct=np.bincount(q.pred,minlength=3); tops=np.sort(q[PROB].to_numpy(),axis=1);w=q.weight.to_numpy()
        rows.append(dict(participant_id=r.participant_id,cohort=r.cohort,score=r.score,model=r.model,truth='中',pred=LABEL[r.pred],
                         gap_to_mid=gap,mid_prob=p[1],winning_prob=p.max(),equal_weight_pred=LABEL[eq.argmax()],category=typ,
                         max_answer_weight=w.max(),max_weight_question=q.question_id.iloc[w.argmax()],
                         answers_low=ct[0],answers_mid=ct[1],answers_high=ct[2],mixed_low_high=bool(ct[0]*ct[2]),
                         mean_answer_top2_gap=(tops[:,-1]-tops[:,-2]).mean(),
                         answers_predicted=''.join(LABEL[q.pred.to_numpy()])))
    csv('middle_person_diagnostics.csv',rows)
    z=pd.DataFrame(rows)
    csv('middle_all_answer_predictions.csv',a.assign(pred_label=LABEL[a.pred.to_numpy()]))
    csv('middle_error_overlap.csv',z.pivot(index='participant_id',columns='model',values='category').reset_index())
    csv('middle_answer_pattern_counts.csv',z.groupby('model').agg(answers_low=('answers_low','sum'),answers_mid=('answers_mid','sum'),
        answers_high=('answers_high','sum'),mixed_people=('mixed_low_high','sum'),people_with_mid_answer=('answers_mid',lambda x:sum(x>0))).reset_index())

def listening():
    previous=pd.read_csv(PREV/'tables/private_listening_key.csv')
    given=set(previous.participant_id)
    record=read('audio_text_discordant_cases.csv')
    new_ids=set(record.participant_id)-given
    paths,_=old_audio.files()
    targets=[k for k in paths if k[0] in new_ids]
    annot=HERE/'annotation'
    (annot/'additional_audio').mkdir(mode=0o700,exist_ok=False)
    rng=np.random.default_rng(SEED+7)
    table=[];key=[]; segments=[]
    # Use the cached VAD settings to recover anonymous clip intervals with the same extractor.
    import librosa
    for i,ix in enumerate(rng.permutation(len(targets)),1):
        pid,q=targets[ix]; path=paths[pid,q]
        code=f'TA{i:03}'; file=f'additional_audio/{code}.wav'
        with path.open('rb') as src,(annot/file).open('xb') as dst:shutil.copyfileobj(src,dst)
        key.append(dict(review_code=code,participant_id=pid,question_id=q))
        table.append(dict(file=file,review_code=code,question_id=q,speech_start_s='',content_start_s='',onset_sound_type='',
                          vad_missed_or_extra='',vad_interval_s='',content_grade='',essential_points_and_notes=''))
        w,_=librosa.load(path,sr=16000,mono=True); intervals,thr=old_audio.runs(w,old_audio.CONFIG)
        segments.extend(dict(review_code=code,segment=j,start_s=u,end_s=v,threshold_dbfs=thr) for j,(u,v) in enumerate(intervals,1))
    pd.DataFrame(table).to_csv(annot/'additional_blind_listening.csv',index=False,encoding='utf-8-sig',mode='x')
    pd.DataFrame(segments).to_csv(annot/'additional_vad_intervals.csv',index=False,encoding='utf-8-sig',mode='x')
    csv('private_additional_key.csv',key)
    js('listening_coverage.json',dict(discordant_people=len(record),already_covered=len(set(record.participant_id)&given),
                                    additional_people=len(new_ids),additional_items=len(table)))

if __name__=='__main__':
    methods={f.__name__:f for f in [vad,features,count_records_cases,quantity,middle,listening]}
    p=argparse.ArgumentParser();p.add_argument('stages',nargs='+',choices=methods);args=p.parse_args()
    require()
    for s in args.stages:
        now=time.monotonic();methods[s]();print(s,'seconds',round(time.monotonic()-now,3),flush=True)
