"""固定候補と学習側特徴選択の被験者分離LOPO。元ファイルは変更しない。"""
from pathlib import Path
import sys,itertools,json,time,warnings
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from sklearn.exceptions import ConvergenceWarning
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261019/comprehension_models'))
from model_utils import classifier,probabilities,aggregate,LABELS,TEXT,sha256
warnings.simplefilter('error',ConvergenceWarning)
POOL=['internal_speech_ratio','continuous_speech_mean_seconds','pause_mean','rms_sd']
BASE=['response_onset_latency_seconds',*POOL[:2]];ALL=list(dict.fromkeys(BASE+POOL))
FIXED={'legacy3':BASE,'core2':POOL[:2],'core3_pause':POOL[:3],'core4':POOL}
SUBSETS=[list(c) for k in range(1,5) for c in itertools.combinations(POOL,k)]
sources=[ROOT/'20261022/expanded_audio_correlations/answer_features_168.csv',ROOT/'20261022/expanded_audio_correlations/recording_features_196.csv',ROOT/'20261019/comprehension_models/artifacts/existing_data_manifest.csv',ROOT/'20261022/audio_inference_8/input_manifest.csv',ROOT/'20261019/comprehension_models/artifacts/training_features_120.csv',ROOT/'20261022/text_audio_comparison/input_features_48.csv',ROOT/'score.csv',ROOT/'20261019/comprehension_models/input_audio/score.csv']
hashes={str(p):sha256(p) for p in sources}
answers=pd.read_csv(sources[0]);recordings=pd.read_csv(sources[1]).set_index('audio_file')
manifest=pd.concat([pd.read_csv(sources[2]),pd.read_csv(sources[3])],ignore_index=True)
d=answers[['participant_id','cohort','question_id',*ALL]].merge(manifest[['participant_id','question_id','normal_audio']],on=['participant_id','question_id'],validate='one_to_one')
for f in ALL:d['normal_'+f]=d.normal_audio.map(recordings[f])
t=pd.concat([pd.read_csv(sources[4]),pd.read_csv(sources[5])],ignore_index=True)
d=d.merge(t[['participant_id','question_id',*TEXT]],on=['participant_id','question_id'],validate='one_to_one')
sc=pd.concat([pd.read_csv(sources[6],encoding='cp932'),pd.read_csv(sources[7])],ignore_index=True).rename(columns={'参加者ID':'participant_id','クラスタ':'true_label'})
d=d.merge(sc[['participant_id','true_label']],on='participant_id',validate='many_to_one').sort_values(['participant_id','question_id']).reset_index(drop=True)
assert len(d)==168 and d.participant_id.nunique()==28 and np.isfinite(d[[*ALL,*TEXT,*['normal_'+f for f in ALL]]]).all().all()
assert d.groupby('participant_id').size().eq(6).all()
def prep(train,test):
    n=train[['normal_'+f for f in ALL]].to_numpy();floor=np.maximum(np.median(abs(n),axis=0)*.1,.001)
    a=(train[ALL].to_numpy()-n)/(abs(n)+floor)
    b=(test[ALL].to_numpy()-test[['normal_'+f for f in ALL]].to_numpy())/(abs(test[['normal_'+f for f in ALL]].to_numpy())+floor)
    med={}
    for q in sorted(train.question_id.unique()):
        ix=train.question_id.eq(q).to_numpy();m=np.median(a[ix],axis=0);med[q]=m.tolist()
        a[ix]-=m;b[test.question_id.eq(q).to_numpy()]-=m
    return a,b,dict(floors=floor.tolist(),question_medians=med)
def fitpred(train,test,a,b,features,mode):
    indices=[ALL.index(f) for f in features];x=a[:,indices];z=b[:,indices]
    if mode=='text_audio':x=np.c_[train[TEXT].to_numpy(),x];z=np.c_[test[TEXT].to_numpy(),z]
    model=classifier().fit(x,train.true_label);return probabilities(model,z)
def measure(y,p):
    cm=confusion_matrix(y,p,labels=LABELS)
    return dict(accuracy=float(accuracy_score(y,p)),macro_f1=float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),
                middle_recall=float(cm[1,1]/cm[1].sum()) if cm[1].sum() else None,
                correct=int(np.trace(cm)),n=len(y),confusion_matrix=cm.tolist())
pred=[];details=[];selections=[];audit=[];inner_scores=[]
def store_prediction(cohort,method,mode,test,p):
    agg=aggregate(p);r=test.iloc[0]
    pred.append(dict(cohort=cohort,method=method,mode=mode,participant_id=r.participant_id,source_cohort=r.cohort,true_label=r.true_label,predicted_label=LABELS[agg.argmax()],**{'prob_'+z:float(agg[j]) for j,z in enumerate(LABELS)}))
    for j,(_,rr) in enumerate(test.iterrows()):details.append(dict(cohort=cohort,method=method,mode=mode,participant_id=rr.participant_id,question_id=rr.question_id,diagnostic_label=LABELS[p[j].argmax()],**{'prob_'+z:float(p[j,k]) for k,z in enumerate(LABELS)}))
def checkpoint():
    pd.DataFrame(pred).to_csv(OUT/'participant_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(selections).to_csv(OUT/'feature_selections.csv',index=False,encoding='utf-8-sig')
start=time.time()
for cohort,data in [('旧20名',d[d.cohort=='旧20名']),('合計28名',d)]:
    ids=sorted(data.participant_id.unique())
    for k,pid in enumerate(ids):
        train=data[data.participant_id!=pid];test=data[data.participant_id==pid]
        assert pid not in set(train.participant_id)
        a,b,pre=prep(train,test);audit.append(dict(cohort=cohort,held_out=pid,**pre))
        for name,features in FIXED.items():
            for mode in ['audio','text_audio']:store_prediction(cohort,name,mode,test,fitpred(train,test,a,b,features,mode))
        # 内側の予測は評価者を除く学習者のみで作る。
        ys=[];preds={(mode,j):[] for mode in ['audio','text_audio'] for j in range(len(SUBSETS))}
        for innerid in sorted(train.participant_id.unique()):
            itr=train[train.participant_id!=innerid];ite=train[train.participant_id==innerid]
            assert pid not in set(itr.participant_id)|set(ite.participant_id)
            ia,ib,_=prep(itr,ite);ys.append(ite.true_label.iloc[0])
            for mode in ['audio','text_audio']:
                for j,features in enumerate(SUBSETS):
                    p=aggregate(fitpred(itr,ite,ia,ib,features,mode));preds[mode,j].append(LABELS[p.argmax()])
        for mode in ['audio','text_audio']:
            ranked=[]
            for j,features in enumerate(SUBSETS):
                m=measure(ys,preds[mode,j]);ranked.append((m['macro_f1'],m['accuracy'],m['middle_recall'],-len(features),-j,j))
                inner_scores.append(dict(cohort=cohort,held_out=pid,mode=mode,features='|'.join(features),**m))
            j=max(ranked)[-1];features=SUBSETS[j]
            selections.append(dict(cohort=cohort,held_out=pid,mode=mode,features='|'.join(features),inner_n=len(ys),inner_macro_f1=max(ranked)[0]))
            store_prediction(cohort,'nested_select',mode,test,fitpred(train,test,a,b,features,mode))
        checkpoint();print(f'[{cohort}] 外側 {k+1}/{len(ids)} 完了 ({time.time()-start:.0f}秒)',flush=True)
pd.DataFrame(details).to_csv(OUT/'answer_diagnostics.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(inner_scores).to_csv(OUT/'inner_selection_scores.csv',index=False,encoding='utf-8-sig')
p=pd.DataFrame(pred);metrics=[]
for (cohort,method,mode),g in p.groupby(['cohort','method','mode']):
    metrics.append(dict(cohort=cohort,method=method,mode=mode,**measure(g.true_label,g.predicted_label)))
pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
sub=[]
for (method,mode,source),g in p[p.cohort=='合計28名'].groupby(['method','mode','source_cohort']):sub.append(dict(method=method,mode=mode,source_cohort=source,**measure(g.true_label,g.predicted_label)))
pd.DataFrame(sub).to_csv(OUT/'pooled_subgroup_metrics.csv',index=False,encoding='utf-8-sig')
# 従来3特徴の旧LOPO予測の完全一致チェック。
reference=pd.read_csv(ROOT/'20261019/comprehension_models/artifacts/lopo_participant_predictions.csv')
for mode in ['audio','text_audio']:
    x=p[(p.cohort=='旧20名')&(p.method=='legacy3')&(p['mode']==mode)].set_index('participant_id')
    y=reference[reference['mode']==mode].set_index('participant_id')
    assert x.predicted_label.eq(y.loc[x.index].predicted_label).all()
assert all(sha256(path)==h for path,h in hashes.items())
(OUT/'metadata.json').write_text(json.dumps(dict(input_sha256=hashes,pool=POOL,baseline=BASE,subsets=SUBSETS,selection_rule='内側Macro-F1、Accuracy、中Recall、少数特徴、固定列順の順',outer_preprocessing=audit,legacy_predictions_reproduced=True,elapsed_seconds=time.time()-start,limitations=['候補の選定に既存28名の探索結果を使用','28名統合は新8名を独立ホールドアウトした評価ではない','テキスト特徴は語彙算出再現性不一致を含む暫定値']),ensure_ascii=False,indent=2),encoding='utf-8')
print(pd.DataFrame(metrics)[['cohort','method','mode','accuracy','macro_f1','middle_recall','correct','n']].to_string(index=False))
