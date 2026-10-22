"""固定分類条件で語彙処理だけを比較。新8名のラベルで条件を調整しない。"""
from pathlib import Path
import sys,json,joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,recall_score,confusion_matrix
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'20261019/comprehension_models'))
import model_utils as m
old=pd.read_csv(ROOT/'20261019/comprehension_models/artifacts/training_features_120.csv')
new=pd.read_csv(ROOT/'20261022/text_audio_comparison/input_features_48.csv')
labels=pd.read_csv(ROOT/'20261019/comprehension_models/input_audio/score.csv')
new['true_label']=new.participant_id.map(labels.set_index('参加者ID')['クラスタ'])
features=pd.read_csv(HERE/'recomputed_text_features_168.csv')
records=[];answer_records=[];metrics=[]
def run(train,test,variant,mode,evaluation):
    prep=m.fit_preprocessor(train)
    def x(d):return d[m.TEXT].to_numpy(float) if mode=='text' else m.transform(d,prep,mode)
    model=m.classifier().fit(x(train),train.true_label)
    p=m.probabilities(model,x(test))
    if evaluation=='old20_train_new8_test' and variant!='historical':
        dest=HERE/'experimental_models';dest.mkdir(exist_ok=True)
        bundle=dict(format_version=m.FORMAT_VERSION,mode=mode,pipeline=model,preprocessor=prep,
                    vocabulary_variant=variant,status='retrospective_validation_not_production',
                    training_participants=sorted(train.participant_id.unique().tolist()),
                    scorer_sha256=m.sha256(HERE/'scorer.py'),concepts_sha256=m.sha256(HERE/'concepts.json'))
        path=dest/f'{variant}_{mode}.joblib';joblib.dump(bundle,path)
        restored=joblib.load(path)
        assert np.array_equal(p,m.probabilities(restored['pipeline'],x(test)))
    for i,(_,r) in enumerate(test.iterrows()):
        answer_records.append(dict(evaluation=evaluation,variant=variant,mode=mode,participant_id=r.participant_id,question_id=r.question_id,true_label=r.true_label,predicted=m.LABELS[p[i].argmax()]))
    for pid in test.participant_id.unique():
        mask=test.participant_id.eq(pid).to_numpy();prob=m.aggregate(p[mask]);truth=test.loc[mask,'true_label'].iloc[0]
        records.append(dict(evaluation=evaluation,variant=variant,mode=mode,participant_id=pid,true_label=truth,predicted=m.LABELS[prob.argmax()],p_low=prob[0],p_middle=prob[1],p_high=prob[2]))
for variant,column in [('historical','vocabulary_score'),('stable_v1','vocabulary_v1'),('material_v2','vocabulary_v2')]:
    frames=[]
    for frame in (old,new):
        d=frame.copy()
        if variant!='historical':
            d=d.drop(columns='vocabulary_score').merge(features[['participant_id','question_id',column]],on=['participant_id','question_id'],validate='one_to_one').rename(columns={column:'vocabulary_score'})
        frames.append(d)
    a,b=frames;both=pd.concat(frames,ignore_index=True)
    for mode in (['audio','text','text_audio'] if variant=='historical' else ['text','text_audio']):
        run(a,b,variant,mode,'old20_train_new8_test')
        for evaluation,frame in [('old20_LOPO',a),('all28_LOPO',both)]:
            for pid in frame.participant_id.unique():run(frame[frame.participant_id.ne(pid)],frame[frame.participant_id.eq(pid)],variant,mode,evaluation)
        print(variant,mode,'完了',flush=True)
pred=pd.DataFrame(records);pred.to_csv(HERE/'participant_predictions.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(answer_records).to_csv(HERE/'answer_predictions.csv',index=False,encoding='utf-8-sig')
for (evaluation,variant,mode),g in pred.groupby(['evaluation','variant','mode'],sort=False):
    metrics.append(dict(evaluation=evaluation,variant=variant,mode=mode,n=len(g),correct=int((g.true_label==g.predicted).sum()),accuracy=accuracy_score(g.true_label,g.predicted),macro_f1=f1_score(g.true_label,g.predicted,labels=m.LABELS,average='macro',zero_division=0),middle_recall=recall_score(g.true_label,g.predicted,labels=['中'],average=None,zero_division=0)[0],confusion_matrix=confusion_matrix(g.true_label,g.predicted,labels=m.LABELS).tolist()))
pd.DataFrame(metrics).to_csv(HERE/'evaluation_metrics.csv',index=False,encoding='utf-8-sig')
(HERE/'evaluation_metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
print(pd.DataFrame(metrics).drop(columns='confusion_matrix').to_string(index=False))
