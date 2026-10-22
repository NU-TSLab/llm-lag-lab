"""旧20名だけで設計・学習し、後から収集した8名へ固定仕様を適用する比較。

既存データ・モデル・DBは変更しない。正解ラベルは評価にのみ使う。
"""
from pathlib import Path
import sys,json,warnings
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from sklearn.exceptions import ConvergenceWarning

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'20261019/comprehension_models'))
import model_utils as m
sys.path.insert(0,str(ROOT/'20261022/temporal_dependency_validation'))
from evaluate import normal_lookup,transform
warnings.simplefilter('error',ConvergenceWarning)

TEXT=['sentence_score','vocabulary_score']
AUDIO=['response_onset_latency_seconds','continuous_speech_mean_seconds','internal_speech_ratio']
TIME3=['continuous_speech_mean_seconds','internal_speech_ratio','pause_mean']
LABELS=list(m.LABELS)

def dataset():
    old=pd.read_csv(ROOT/'20261019/comprehension_models/artifacts/training_features_120.csv')
    new=pd.read_csv(ROOT/'20261022/text_audio_comparison/input_features_48.csv')
    scores=pd.read_csv(ROOT/'20261019/comprehension_models/input_audio/score.csv')
    new['true_label']=new.participant_id.map(scores.set_index('参加者ID')['クラスタ'])
    old['cohort']='old20';new['cohort']='new8'
    base=pd.concat([old,new],ignore_index=True)
    v1=pd.read_csv(ROOT/'20261022/vocabulary_stability_repair/recomputed_text_features_168.csv')
    base=base.drop(columns='vocabulary_score').merge(v1[['participant_id','question_id','vocabulary_v1']],
               on=['participant_id','question_id'],how='left',validate='one_to_one').rename(columns={'vocabulary_v1':'vocabulary_score'})
    ids=json.loads((ROOT/'20261022/onset_fluency_validation/private/id_map.json').read_text())
    base['participant_id']=base.participant_id.map(ids)
    ext=normal_lookup(pd.read_csv(ROOT/'20261022/temporal_dependency_validation/answer_features_168.csv'))
    cols=['participant_id','question_id','pause_mean','normal_pause_mean']
    base=base.merge(ext[cols],on=['participant_id','question_id'],validate='one_to_one')
    for f in AUDIO:
        z=base.merge(ext[['participant_id','question_id',f]],on=['participant_id','question_id'],suffixes=('','_reconstructed'),validate='one_to_one')
        assert np.allclose(z[f],z[f+'_reconstructed'],atol=1e-8)
    assert len(base)==168 and base.participant_id.nunique()==28 and base[TEXT+AUDIO+['pause_mean','normal_pause_mean']].notna().all().all()
    assert base.groupby('participant_id').size().eq(6).all() and base.groupby('participant_id').true_label.nunique().eq(1).all()
    assert set(base[base.cohort=='new8'].true_label)=={'低','中'}
    return base

def probs(clf,x):return m.probabilities(clf,x)
def fit_prob(tr,te,audio_features=AUDIO):
    xt=tr[TEXT].to_numpy(float);zt=te[TEXT].to_numpy(float)
    xa,za=transform(tr,te,audio_features)
    text=m.classifier().fit(xt,tr.true_label)
    audio=m.classifier().fit(xa,tr.true_label)
    early=m.classifier().fit(np.c_[xt,xa],tr.true_label)
    return probs(text,zt),probs(audio,za),probs(early,np.c_[zt,za]),(xa,za)

def temperature(p,T):
    q=np.maximum(p,1e-12)**(1/T)
    return q/q.sum(axis=-1,keepdims=True)

def inner_probabilities(tr,audio_features=AUDIO):
    rows=[]
    for pid in sorted(tr.participant_id.unique()):
        a=tr[tr.participant_id.ne(pid)];b=tr[tr.participant_id.eq(pid)]
        pt,pa,pe,_=fit_prob(a,b,audio_features)
        for i,(_,r) in enumerate(b.iterrows()):
            rows.append((r.participant_id,r.question_id,r.true_label,pt[i],pa[i],pe[i]))
    return rows

def config_from_inner(rows):
    p=np.stack([r[3] for r in rows])
    byid={}
    for pid,q,label,pt,pa,pe in rows:byid.setdefault(pid,[]).append((label,pt,pa))
    # 一人の6回答を独立正解と数えず、参加者単位のOOF対数損失で校正する。
    grid=[.75,1.,1.5,2.]
    def participant_log_loss(t):
        ll=[]
        for items in byid.values():
            agg=m.aggregate(np.stack([temperature(pt,t) for _,pt,_ in items]))
            ll.append(-np.log(max(agg[LABELS.index(items[0][0])],1e-12)))
        return np.mean(ll)
    T=min(grid,key=participant_log_loss)
    weights=[.25,.5,.75]
    scores=[]
    for w in weights:
        yy=[];pp=[]
        for pid,items in byid.items():
            ps=np.stack([(1-w)*temperature(t,T)+w*a for _,t,a in items]);agg=m.aggregate(ps)
            yy.append(items[0][0]);pp.append(LABELS[agg.argmax()])
        scores.append((f1_score(yy,pp,labels=LABELS,average='macro',zero_division=0),accuracy_score(yy,pp),-abs(w-.5),-w,w))
    w=max(scores)[-1]
    margin=np.sort(temperature(p,T),axis=1)
    threshold=float(np.quantile(margin[:,-1]-margin[:,-2],.5))
    return dict(temperature=T,audio_weight=w,selective_margin_threshold=threshold,
                inner_participants=len(byid),inner_answers=len(rows))

def aggregate_rows(te,prob,method,config):
    out=[]
    for pid in te.participant_id.unique():
        ix=te.participant_id.eq(pid).to_numpy();r=te[ix].iloc[0];agg=m.aggregate(prob[ix])
        out.append(dict(method=method,participant_id=pid,cohort=r.cohort,true_label=r.true_label,
                        predicted=LABELS[agg.argmax()],**{f'p_{lab}':agg[j] for j,lab in enumerate(LABELS)},
                        **{f'config_{k}':v for k,v in config.items() if k in ['temperature','audio_weight','selective_margin_threshold']}))
    return out

def participant_first(tr,te,features=AUDIO):
    xa,za=transform(tr,te,features)
    train=tr[['participant_id','true_label']].copy()
    test=te[['participant_id','true_label']].copy()
    for i,f in enumerate(TEXT):train[f]=tr[f].to_numpy(float);test[f]=te[f].to_numpy(float)
    for i,f in enumerate(features):train['audio_'+f]=xa[:,i];test['audio_'+f]=za[:,i]
    cols=[*TEXT,*('audio_'+f for f in features)]
    train=train.groupby(['participant_id','true_label'],as_index=False)[cols].mean()
    test=test.groupby(['participant_id','true_label'],as_index=False)[cols].mean()
    assert len(train)==tr.participant_id.nunique() and len(test)==te.participant_id.nunique()
    clf=m.classifier().fit(train[cols],train.true_label)
    return dict(zip(test.participant_id,probs(clf,test[cols])))

def fold(tr,te,calibrate=True,need_config=True):
    assert not set(tr.participant_id)&set(te.participant_id)
    cfg=config_from_inner(inner_probabilities(tr)) if need_config else dict(temperature=1.,audio_weight=.5,selective_margin_threshold=.2)
    pt,pa,pe,_=fit_prob(tr,te)
    pc=temperature(pt,cfg['temperature'])
    w=cfg['audio_weight']
    late=(1-w)*pc+w*pa
    margin=np.sort(pc,axis=1);uncertain=(margin[:,-1]-margin[:,-2])<cfg['selective_margin_threshold']
    selective=pc.copy();selective[uncertain]=.5*pc[uncertain]+.5*pa[uncertain]
    # 答えの長さやVADの追加特徴が必ず有効という仮定を置かない。
    _,_,pe_time,_=fit_prob(tr,te,TIME3)
    method_prob={'text':pt,'calibrated_text':pc,'audio':pa,'early':pe,'late_selected':late,'late_equal':.5*pc+.5*pa,
                 'selective':selective,'early_time3':pe_time}
    res=[]
    for method,p in method_prob.items():res.extend(aggregate_rows(te,p,method,cfg))
    pf=participant_first(tr,te)
    for pid,prob in pf.items():
        r=te[te.participant_id.eq(pid)].iloc[0]
        res.append(dict(method='participant_first',participant_id=pid,cohort=r.cohort,true_label=r.true_label,
                        predicted=LABELS[prob.argmax()],**{f'p_{lab}':prob[j] for j,lab in enumerate(LABELS)},
                        **{f'config_{k}':v for k,v in cfg.items() if k in ['temperature','audio_weight','selective_margin_threshold']}))
    return res,cfg,dict(uncertain_answers=int(uncertain.sum()),total_answers=len(te))

def summarize(g):
    y=g.true_label;yp=g.predicted;cm=confusion_matrix(y,yp,labels=LABELS)
    return dict(n=len(g),correct=int((y==yp).sum()),accuracy=accuracy_score(y,yp),
                macro_f1=f1_score(y,yp,labels=LABELS,average='macro',zero_division=0),
                middle_recall=cm[1,1]/cm[1].sum() if cm[1].sum() else np.nan,confusion_matrix=cm.tolist())

def main():
    d=dataset();old=d[d.cohort=='old20'];new=d[d.cohort=='new8']
    output=[];configs=[]
    for k,pid in enumerate(sorted(old.participant_id.unique()),1):
        tr=old[old.participant_id.ne(pid)];te=old[old.participant_id.eq(pid)]
        rows,cfg,gate=fold(tr,te)
        output.extend(dict(evaluation='old20_LOPO',**r) for r in rows)
        configs.append(dict(evaluation='old20_LOPO',heldout=pid,**cfg,**gate))
        if k%5==0:print('旧20名 LOPO',k,'/20',flush=True)
    rows,cfg,gate=fold(old,new)
    output.extend(dict(evaluation='old20_train_new8_test',**r) for r in rows)
    configs.append(dict(evaluation='old20_train_new8_test',heldout='new8_all',**cfg,**gate))
    pred=pd.DataFrame(output).sort_values(['evaluation','method','participant_id'])
    for ev,g in pred.groupby('evaluation'):
        assert g.groupby('method').size().eq(g.participant_id.nunique()).all()
    pred.to_csv(HERE/'participant_predictions.csv',index=False,encoding='utf-8-sig')
    compact=pred[pred.method.isin(['text','audio','early','late_equal','late_selected','selective','participant_first'])]
    comparison=compact.pivot(index=['evaluation','participant_id','cohort','true_label'],columns='method',values='predicted').reset_index()
    comparison.columns.name=None
    comparison['text_correct']=comparison.text.eq(comparison.true_label)
    comparison['early_correct']=comparison.early.eq(comparison.true_label)
    comparison['early_change']=np.select([~comparison.text_correct & comparison.early_correct,
                                           comparison.text_correct & ~comparison.early_correct],
                                          ['音声追加で改善','音声追加で悪化'],default='正誤は不変')
    comparison.to_csv(HERE/'participant_comparison.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(configs).to_csv(HERE/'training_only_fusion_choices.csv',index=False,encoding='utf-8-sig')
    mets=[];pairs=[];rng=np.random.default_rng(20261022)
    for (ev,method),g in pred.groupby(['evaluation','method']):
        g=g.sort_values('participant_id');mets.append(dict(evaluation=ev,method=method,**summarize(g)))
        ref=pred[(pred.evaluation==ev)&(pred.method=='text')].sort_values('participant_id')
        assert np.array_equal(g.participant_id.to_numpy(),ref.participant_id.to_numpy())
        delta=(g.true_label==g.predicted).to_numpy(int)-(ref.true_label==ref.predicted).to_numpy(int)
        n=len(delta);up=int((delta==1).sum());down=int((delta==-1).sum())
        boot=rng.integers(0,n,(10000,n));ci=np.quantile(delta[boot].mean(axis=1),[.025,.975])
        pairs.append(dict(evaluation=ev,method=method,improved=up,worsened=down,accuracy_delta=delta.mean(),
                          ci_low=ci[0],ci_high=ci[1],exact_mcnemar_p=binomtest(up,up+down,.5).pvalue if up+down else 1.))
    metric_frame=pd.DataFrame(mets)
    historical=pd.read_csv(ROOT/'20261022/vocabulary_stability_repair/evaluation_metrics.csv')
    historical=historical[historical.variant.eq('stable_v1')&historical.evaluation.isin(['old20_LOPO','old20_train_new8_test'])]
    for _,r in historical.iterrows():
        method={'text':'text','text_audio':'early'}[r['mode']]
        z=metric_frame[(metric_frame.evaluation==r.evaluation)&(metric_frame.method==method)]
        assert len(z)==1 and z.iloc[0]['correct']==r['correct'],(r.evaluation,method)
    metric_frame.to_csv(HERE/'metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(pairs).to_csv(HERE/'paired_changes_vs_text.csv',index=False,encoding='utf-8-sig')
    settings=dict(text='sentence_score + deterministic stable_v1 vocabulary score',audio=AUDIO,
                  time3=TIME3,model='multiclass LR L2 C=.1 balanced, train-only median imputation and RobustScaler',
                  augmentation='none',training='old20 only',additional_cohort='new8 never used for fitting/selection in this script',
                  truth='participant postreading test class, six answers inherit it',
                  caveat='new8 outcomes were previously inspected in this research: not untouched confirmatory holdout',
                  source_sha256={str(path.relative_to(ROOT)):m.sha256(path) for path in [
                    ROOT/'20261019/comprehension_models/artifacts/training_features_120.csv',
                    ROOT/'20261022/text_audio_comparison/input_features_48.csv',
                    ROOT/'20261022/vocabulary_stability_repair/recomputed_text_features_168.csv',
                    ROOT/'20261022/temporal_dependency_validation/answer_features_168.csv']})
    (HERE/'settings.json').write_text(json.dumps(settings,ensure_ascii=False,indent=2))
    print(pd.DataFrame(mets)[['evaluation','method','correct','n','accuracy','macro_f1','middle_recall']].to_string(index=False),flush=True)
if __name__=='__main__':main()
