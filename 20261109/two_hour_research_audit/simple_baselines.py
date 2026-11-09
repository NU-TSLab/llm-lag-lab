"""No-feature and training-question-majority controls. Tie-break is fixed Low/Mid/High order."""
from common import *

def majority(y):return int(np.bincount(y,minlength=3).argmax())

def main():
    d=Data();rows=[];people=[];person_y=np.array([LABELS.index(x) for x in d.g['d'].groupby('participant_id').true_label.first().reindex(d.ids)])
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for train,test in d.splits(scope):
            tr=d.rows(train);te=d.rows(test);global_q=majority(d.y[tr]);question_modes={q:majority(d.y[tr[d.q[tr]==q]]) for q in range(6)}
            for index in te:
                for family,value in [('always_low',0),('training_majority',global_q),('training_question_majority',question_modes[d.q[index]])]:
                    rows.append(dict(scope=scope,family=family,participant_id=d.ids[d.who[index]],question_id=f'q{d.q[index]+1}',truth=LABELS[d.y[index]],predicted=LABELS[value]))
            pmajor=majority(person_y[list(train)])
            for person in test:
                for family,value in [('always_low',0),('training_majority',pmajor)]:people.append(dict(scope=scope,family=family,participant_id=d.ids[person],truth=LABELS[person_y[person]],predicted=LABELS[value]))
    for target,values in [('answer',rows),('participant',people)]:
        f=pd.DataFrame(values);metrics=[]
        for key,z in f.groupby(['scope','family']):metrics.append(dict(zip(['scope','family'],key),**metric([LABELS.index(x) for x in z.truth],[LABELS.index(x) for x in z.predicted])))
        csv_new(f'baselines/{target}_predictions.csv',f);csv_new(f'baselines/{target}_metrics.csv',metrics)
        print(target,pd.DataFrame(metrics).to_string(index=False))
    md_new('baselines/注意事項.md','多数派は各学習分割内だけで計算し、同数なら低→中→高の順にする。旧20名の被験者クラスは低7・中6・高7であり、学習側多数派のLOPOでは低の人を外すと高、高の人を外すと低が多数となる。このため極端に低いLOPO成績になり得るが、処理の不具合ではない。固定「全員低」の基準も併記し、都合よく低くなる基準だけを比較相手にしない。')
if __name__=='__main__':main()
