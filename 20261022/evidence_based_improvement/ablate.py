"""固定した旧20名学習・追加8名評価で、音声特徴の除外と補正を点検。"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from compare import dataset,m,ROOT,HERE,TEXT,AUDIO,LABELS

SETTINGS={
 'original3':(AUDIO,True,True),
 'without_onset':(AUDIO[1:],True,True),
 'without_run':([AUDIO[0],AUDIO[2]],True,True),
 'without_ratio':(AUDIO[:2],True,True),
 'no_speaker_correction':(AUDIO,False,True),
 'no_question_correction':(AUDIO,True,False),
 'no_corrections':(AUDIO,False,False),
}

def make_x(train,test,features,speaker,question):
    a=train[features].to_numpy(float).copy();b=test[features].to_numpy(float).copy()
    if speaker:
        for j,f in enumerate(features):
            na=train['normal_'+f].to_numpy(float);nb=test['normal_'+f].to_numpy(float)
            floor=max(np.median(np.abs(na))*.1,.001)
            a[:,j]=(a[:,j]-na)/(np.abs(na)+floor)
            b[:,j]=(b[:,j]-nb)/(np.abs(nb)+floor)
    if question:
        for q in train.question_id.unique():
            ia=train.question_id.eq(q).to_numpy();ib=test.question_id.eq(q).to_numpy()
            med=np.median(a[ia],axis=0)
            a[ia]-=med;b[ib]-=med
    return a,b

def one_fold(train,test):
    out=[]
    for setting,(features,speaker,question) in SETTINGS.items():
        a,b=make_x(train,test,features,speaker,question)
        for mode in ['audio','early']:
            x,z=(a,b) if mode=='audio' else (np.c_[train[TEXT].to_numpy(float),a],np.c_[test[TEXT].to_numpy(float),b])
            clf=m.classifier().fit(x,train.true_label);p=m.probabilities(clf,z)
            for pid in test.participant_id.unique():
                ix=test.participant_id.eq(pid).to_numpy();r=test[ix].iloc[0];agg=m.aggregate(p[ix])
                out.append(dict(setting=setting,mode=mode,participant_id=pid,cohort=r.cohort,true_label=r.true_label,
                                predicted=LABELS[agg.argmax()],**{f'p_{lab}':agg[j] for j,lab in enumerate(LABELS)}))
    return out

def main():
    d=dataset();old=d[d.cohort=='old20'];new=d[d.cohort=='new8'];rows=[]
    for pid in sorted(old.participant_id.unique()):
        rows.extend(dict(evaluation='old20_LOPO',**z) for z in one_fold(old[old.participant_id.ne(pid)],old[old.participant_id.eq(pid)]))
    rows.extend(dict(evaluation='old20_train_new8_test',**z) for z in one_fold(old,new))
    pred=pd.DataFrame(rows);pred.to_csv(HERE/'ablation_predictions.csv',index=False,encoding='utf-8-sig')
    metrics=[]
    for (ev,setting,mode),g in pred.groupby(['evaluation','setting','mode']):
        cm=confusion_matrix(g.true_label,g.predicted,labels=LABELS)
        metrics.append(dict(evaluation=ev,setting=setting,mode=mode,n=len(g),correct=int(np.trace(cm)),
            accuracy=accuracy_score(g.true_label,g.predicted),macro_f1=f1_score(g.true_label,g.predicted,labels=LABELS,average='macro',zero_division=0),
            middle_recall=cm[1,1]/cm[1].sum() if cm[1].sum() else np.nan,confusion_matrix=cm.tolist()))
    pd.DataFrame(metrics).to_csv(HERE/'ablation_metrics.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(metrics)[['evaluation','setting','mode','correct','n','macro_f1','middle_recall']].to_string(index=False))

if __name__=='__main__':main()
