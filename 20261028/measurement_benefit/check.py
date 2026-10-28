"""測定条件の感度と、既聴取開始時刻の部分置換による診断。"""
from pathlib import Path
import os,sys,json
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261022/evidence_based_improvement'));import compare as b
m=b.m;data=b.dataset();F=b.AUDIO;ON=F[0]
sens=pd.read_csv(ROOT/'20261022/temporal_dependency_validation/vad_sensitivity_features.csv')
conditions={}
for name,g in sens.groupby('setting'):
    cols=F+['normal_'+f for f in F]
    conditions[name]=data.drop(columns=cols).merge(g[['participant_id','question_id',*cols]],on=['participant_id','question_id'],validate='one_to_one')
manual={('P001','q1'):.5,('P001','q3'):5.,('P009','q3'):2.5,('P023','q2'):2.,('P023','q3'):19.,('P023','q5'):4.,('P024','q2'):2.,('P027','q3'):6.}
for variant,t in [('manual_mid',2.5),('manual_lower',2.),('manual_upper',3.)]:
    z=data.copy()
    for (pid,q),value in manual.items():z.loc[z.participant_id.eq(pid)&z.question_id.eq(q),ON]=t if (pid,q)==('P009','q3') else value
    conditions[variant]=z
conditions['omit_onset']=data.copy()
(OUT/'protocol.json').write_text(json.dumps({'main_target':'被験者総得点ラベル','conditions':list(conditions),'manual_events':[dict(participant_id=p,question_id=q,first_voice=t) for (p,q),t in manual.items()],
 'limitations':'手動時刻はユーザー概数・旧群8回答のみ。基準音声/他回答の時刻、発話割合等は未修正。全件の同一定義での修正ではなく感度分析。フィラー再転記/内容ラベル変更はしていない。','model':'既存 LR C=.1、基準音声相対差、質問中央値、6回答確信度加重平均'},ensure_ascii=False,indent=2))
rows=[]
for condition,d in conditions.items():
    for ev,whole in [('old20_LOPO',d[d.cohort=='old20']),('all28_LOPO',d),('old20_to_new8',d)]:
        ids=sorted(whole.participant_id.unique()) if ev!='old20_to_new8' else ['new8']
        for pid in ids:
            tr=whole[whole.participant_id.ne(pid)] if pid!='new8' else whole[whole.cohort=='old20']
            te=whole[whole.participant_id.eq(pid)] if pid!='new8' else whole[whole.cohort=='new8']
            assert not set(tr.participant_id)&set(te.participant_id)
            fs=F[1:] if condition=='omit_onset' else F
            x,z=b.transform(tr,te,fs)
            for mode in ['text','audio','fusion']:
                a=tr[b.TEXT].to_numpy() if mode=='text' else x if mode=='audio' else np.c_[tr[b.TEXT],x]
                c=te[b.TEXT].to_numpy() if mode=='text' else z if mode=='audio' else np.c_[te[b.TEXT],z]
                clf=m.classifier().fit(a,tr.true_label);p=m.probabilities(clf,c)
                for pp in te.participant_id.unique():
                    mask=te.participant_id.eq(pp);pred=m.aggregate(p[mask]).argmax();y=te[mask].iloc[0].true_label
                    rows.append(dict(condition=condition,evaluation=ev,mode=mode,participant_id=pp,truth=y,predicted=m.LABELS[pred],correct=int(m.LABELS[pred]==y)))
        print(condition,ev,'完了',flush=True)
p=pd.DataFrame(rows);p.to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig')
metrics=[];paired=[];rng=np.random.default_rng(20261028)
for (condition,ev,mode),g in p.groupby(['condition','evaluation','mode']):
    metrics.append(dict(condition=condition,evaluation=ev,mode=mode,n=len(g),correct=int(g.correct.sum()),accuracy=g.correct.mean(),macro_f1=f1_score(g.truth,g.predicted,labels=m.LABELS,average='macro',zero_division=0),cm=json.dumps(confusion_matrix(g.truth,g.predicted,labels=m.LABELS).tolist())))
    ref=p[(p.condition=='gap_0.15')&(p.evaluation==ev)&(p['mode']==mode)][['participant_id','correct']]
    z=g.merge(ref,on='participant_id',suffixes=('','_ref'),validate='one_to_one');delta=(z.correct-z.correct_ref).to_numpy()
    boot=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
    paired.append(dict(condition=condition,evaluation=ev,mode=mode,improved=int((delta>0).sum()),worsened=int((delta<0).sum()),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
met=pd.DataFrame(metrics);met.to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig');pd.DataFrame(paired).to_csv(OUT/'paired_changes.csv',index=False,encoding='utf-8-sig')
print(met[met['mode']=='fusion'].to_string(index=False))
