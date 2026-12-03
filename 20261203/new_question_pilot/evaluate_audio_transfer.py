"""Frozen-protocol acoustic transfer to two newly worded oral tests, with original LOPO controls."""
import argparse
from pathlib import Path
import json
import sys

from inspect_audio import HERE, ROOT, PEOPLE

sys.path.insert(0,str(ROOT/'diagnosis'))
from run import Data, ex, np, pd, write, measure
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import make_pipeline

CORE=['onset','run_mean','ratio']
LABELS=['低','中','高']
SCORES={'N01':64,'N02':72}
MODES={
    '主要_連続時間と発話割合_基準補正':([1,2],'relative',False),
    '感度_従来3特徴_基準補正':([0,1,2],'relative',False),
    '感度_連続時間と発話割合_補正なし':([1,2],'raw',False),
    '感度_連続発話時間のみ_基準補正':([1],'relative',False),
    '旧データ専用_従来3特徴と設問補正':([0,1,2],'relative',True),
}
DESCRIPTION=['duration_seconds','span','onset','run_mean','ratio','pause_mean','active_raw','flux','post2_speech_ratio','f0_mean','f0_std']


def prep(old,ref,indices,person_q,new=None,new_ref=None,cols=None,kind='relative',center=False):
    f=np.maximum(.1*np.median(np.abs(ref[indices]),axis=0),.001)
    p=old.copy() if kind=='raw' else (old-ref)/(np.abs(ref)+f)
    if center:
        assert new is None, 'Do not assign old question corrections to the new questions.'
        for q in range(6):p[person_q==q]-=np.median(p[indices[person_q[indices]==q]],axis=0)
    pre=make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(p[indices][:,cols])
    z=pre.transform(p[:,cols]);w=None
    if new is not None:
        p2=new.copy() if kind=='raw' else (new-new_ref)/(np.abs(new_ref)+f)
        w=pre.transform(p2[:,cols]);
    return z,w,f


def classify(z,tr,target,predict):
    y=target[tr];count=np.bincount(y,minlength=3);assert all(count>0)
    model=ex.classifier(.1,None).fit(z[tr],y,sample_weight=len(tr)/(3*count[y]))
    assert np.array_equal(model.classes_,np.arange(3)) and max(model.n_iter_)<3000
    pr=model.predict_proba(predict);assert np.isfinite(pr).all() and np.allclose(pr.sum(1),1)
    return pr


def aggregate(pr):
    pool=ex.pool(pr,[0,1,2]);q=pool['three']
    return dict(prediction=LABELS[int(q.argmax())],p_low=q[0],p_middle=q[1],p_high=q[2],
        ordinal_index=float(q@np.arange(3)),top_gap=float(np.diff(np.sort(q)[-2:])[0]),max_answer_weight=float(pool['weights'].max())),pool['weights']


def descriptions(d,f):
    src=ROOT/'20261113/weighted_score_audio_correlations';a=pd.read_csv(src/'answer_features_168.csv');b=pd.read_csv(src/'baseline_features_28.csv')
    assert a.shape[0]==168 and b.shape[0]==28
    a=a.set_index(['participant_id','question_id']).loc[pd.MultiIndex.from_frame(d.x[['participant_id','question_id']])].reset_index()
    b=b.set_index('participant_id').loc[d.ids];ref=d.reference;assert np.allclose(a[CORE],d.raw)
    floor=np.maximum(.1*np.median(np.abs(ref),axis=0),.001)
    old=a.copy();new=f[f.question_id!='normal'].copy();fb=f[f.question_id.eq('normal')].set_index('pilot_id')
    for col,j in zip(CORE,range(3)):
        old['relative_'+col]=(old[col]-ref[:,j])/(np.abs(ref[:,j])+floor[j]);bas=new.pilot_id.map(fb[col]);new['relative_'+col]=(new[col]-bas)/(np.abs(bas)+floor[j])
    cols=DESCRIPTION+['relative_'+c for c in CORE]
    op=old.groupby('participant_id')[cols].mean().loc[d.ids];npf=new.groupby('pilot_id')[cols].mean()
    ps=[];stats=[];comparisons=[]
    for feat in cols:
        ok=np.isfinite(op[feat]);rho=float(spearmanr(op.loc[ok,feat],d.scores[ok]).statistic)
        z=op[feat].dropna().to_numpy();q=np.quantile(z,[0,.1,.5,.9,1])
        match=npf.loc['N02',feat]-npf.loc['N01',feat]
        valid=new.pivot(index='question_id',columns='pilot_id',values=feat).dropna();sign=valid.N02-valid.N01
        ps.append(dict(feature=feat,old28_n=len(z),old28_rho=rho,prev_min=q[0],prev_p10=q[1],prev_median=q[2],prev_p90=q[3],prev_max=q[4],
            new_N01_mean=npf.loc['N01',feat],new_N02_mean=npf.loc['N02',feat],difference_N02_minus_N01=match,
            direction_same_as_prior_rho=bool(np.sign(match)==np.sign(rho)) if np.isfinite(match) else None,
            q_N02_greater=int(sign.gt(0).sum()),q_N01_greater=int(sign.lt(0).sum()),q_matched_valid=len(sign),
            q_equal=int(sign.eq(0).sum())))
        med=new.groupby('pilot_id')[feat].median()
        for pid,v in npf[feat].items():
            stats.append(dict(feature=feat,pilot_id=pid,mean=v,median=med[pid],reference_percentile=100*np.mean(z<=v) if np.isfinite(v) else None,
                valid_answers=int(new.loc[new.pilot_id.eq(pid),feat].notna().sum())))
    for qid,sub in new.groupby('question_id'):
        for col in cols:
            v=sub.set_index('pilot_id')[col];comparisons.append(dict(question=qid,feature=col,N01=v['N01'],N02=v['N02'],difference=v['N02']-v['N01']))
    return old,new,ps,stats,comparisons,floor


def evaluate(feature_folder,out):
    if out.exists():raise FileExistsError(out)
    fp=feature_folder/'音声特徴_全14録音.csv';f=pd.read_csv(fp).sort_values(['pilot_id','question_id']);feature_hash=ex.sha(fp)
    assert len(f)==14 and f.groupby('pilot_id').size().eq(7).all()
    d=Data();assert len(d.ids)==28
    o,n,statistics,summary,by_q,floor=descriptions(d,f)
    bas=f[f.question_id.eq('normal')].set_index('pilot_id');y2=n[CORE].to_numpy();norm2=bas.loc[n.pilot_id,CORE].to_numpy()
    y=d.coarse[d.who];old_check=pd.read_csv(ROOT/'diagnosis/tables/participant_predictions.csv').query('model=="audio"').set_index(['scope','participant_id']).sort_index()
    history=[];preds=[];answers=[];ablations=[]
    for method,(features,correction,q_adj) in MODES.items():
        info=dict(cols=features,kind=correction,center=q_adj)
        for scope,tests in [('旧28名LOPO',d.splits('all28')),('旧20名から追加8名',d.splits('old20_to_new8'))]:
            ys=[];zs=[]
            for tr,te in tests:
                ti=d.rows(tr);ri=np.concatenate([d.person_rows[i] for i in te]);z,_,_=prep(d.raw,d.reference,ti,d.slots,**info)
                p=classify(z,ti,y,z[ri])
                for j,i in enumerate(te):
                    rp,_=aggregate(p[j*6:(j+1)*6]);zs.append(LABELS.index(rp['prediction']));ys.append(d.coarse[i])
                    if q_adj:
                        k={'旧28名LOPO':'lopo','旧20名から追加8名':'old20_new8'}[scope]
                        st=old_check.loc[(k,d.ids[i]),['p_low','p_mid','p_high']].to_numpy(float)
                        assert np.allclose(st,[rp['p_low'],rp['p_middle'],rp['p_high']],atol=1e-10)
            history.append(dict(scope=scope,method=method,**measure(np.array(ys),np.array(zs))))
        if q_adj:continue
        for label,train in [('旧28名',np.arange(28)),('旧20名',d.old)]:
            tr=d.rows(train);z,w,fo=prep(d.raw,d.reference,tr,d.slots,new=y2,new_ref=norm2,**info)
            pr=classify(z,tr,y,w)
            for pid,rows in n.groupby('pilot_id',sort=False).indices.items():
                a=pr[rows];rp,weights=aggregate(a);order=n.iloc[rows].question_id
                preds.append(dict(training=label,method=method,pilot_id=pid,new_written_score=SCORES[pid],**rp,
                    assumed_only_label_if_old_thresholds=LABELS[np.searchsorted([36,56],SCORES[pid],side='right')]))
                for local,(q,p,w1) in enumerate(zip(order,a,weights)):
                    answers.append(dict(training=label,method=method,pilot_id=pid,question_id=q,p_low=p[0],p_middle=p[1],p_high=p[2],weight=w1,
                        label=LABELS[int(p.argmax())]))
                    omit,_=aggregate(np.delete(a,local,axis=0));ablations.append(dict(training=label,method=method,pilot_id=pid,excluded=q,**omit))
    preds=pd.DataFrame(preds);metrics=[]
    for (tr,m),x in preds.groupby(['training','method'],sort=False):
        t=x.set_index('pilot_id');a=t.loc['N01'];b=t.loc['N02'];metrics.append(dict(training=tr,method=m,
           both_match_if_imposing_old_thresholds=int(x.assumed_only_label_if_old_thresholds.eq(x.prediction).sum()),nominal_assumption_n=2,
           high_probability_rank_agrees=bool(b.p_high>a.p_high),ordinal_rank_agrees=bool(b.ordinal_index>a.ordinal_index),
           formal_accuracy='not definable: new score scale and thresholds not validated'))
    assert ex.sha(fp)==feature_hash
    out.mkdir(parents=True)
    for name,data in [('旧データでの再現・補正比較.csv',history),('新規2名の予測.csv',preds),('新規2名_条件ごとの比較.csv',metrics),
        ('回答ごとの予測確率と重み.csv',answers),('1回答除外の診断.csv',ablations),('旧28名と新規2名の特徴比較.csv',statistics),
        ('新規2名の特徴量_平均中央値.csv',summary),('新2名_同一設問での差.csv',by_q)]:write(out,name,data)
    write(out,'12回答の特徴_基準補正あり.csv',n)
    (out/'検証.json').write_text(json.dumps(dict(n_training=28,pilot_participants=list(PEOPLE),n_answers=12,n_normal=2,
        baseline_correction='(answer−normal)/(|normal|+floor); floor = max(.1 × median absolute train normal, .001)',
        baseline_floor_all28=dict(zip(CORE,floor.tolist())),legacy_reproduced=True,
        primary='relative run mean and speech ratio; no old-question median; no verified stimulus clock for onset',
        aggregation='same max(top1−top2,.05) weighted mean of answer probabilities; class-weight-balanced logistic regression C=0.1',
        test_scores_used_in_training_or_thresholds=False,question_ids_not_treated_as_identical=True,
        current_scores='continuous descriptors from revised test; no official three-class target'),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--features',type=Path,default=HERE/'features');p.add_argument('--out',type=Path,default=HERE/'results');a=p.parse_args();evaluate(a.features,a.out)
