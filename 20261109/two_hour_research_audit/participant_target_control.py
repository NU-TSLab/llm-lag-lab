"""Keep the original participant-score target separate from the answer-content target."""
from common import *
from sparse_text_control import SparseData
from text_length_control import LengthData

def aggregate(p):
    s=np.sort(p,axis=1);w=np.maximum(s[:,-1]-s[:,-2],.05);out=np.average(p,axis=0,weights=w);return out/out.sum()

class ParticipantEvaluator(Evaluator):
    def __init__(self,data):
        truth=np.array([LABELS.index(x) for x in data.g['d'].true_label]);super().__init__(data,truth)
        self.py=np.array([int(truth[data.person_rows[i][0]]) for i in range(28)])
        assert all(len(set(truth[ix]))==1 for ix in data.person_rows.values())
    def choose(self,train,family):
        scores=[]
        for config,(c,w) in enumerate(CONFIGS):
            actual=[];pred=[]
            for person in train:
                inner=tuple(p for p in train if p!=person);pr=self.prob(inner,[person],family,config)
                actual.append(self.py[person]);pred.append(int(aggregate(pr).argmax()))
            mm=metric(actual,pred);scores.append((mm['macro_f1'],mm['balanced_accuracy'],mm['accuracy'],-config,config))
            self.inner.append(dict(train_people=';'.join(self.d.ids[p] for p in sorted(train)),family=family,config=config,C=c,class_weight=str(w),**mm))
        return max(scores)[-1]
    def evaluate_person(self,scope,families,nested=False):
        rows=[];choices=[]
        for fold,(train,test) in enumerate(self.d.splits(scope)):
            for family in families:
                config=self.choose(train,family) if nested else 0;pr=self.prob(train,test,family,config);ix=self.d.rows(test)
                for person in test:
                    p=aggregate(pr[self.d.who[ix]==person]);rows.append(dict(scope=scope,stage='nested' if nested else 'fixed',family=family,
                      participant_id=self.d.ids[person],cohort=self.d.cohort[person],truth=LABELS[self.py[person]],predicted=LABELS[p.argmax()],p_low=p[0],p_mid=p[1],p_high=p[2],config=config))
                choices.append(dict(scope=scope,fold=fold,family=family,nested=nested,train_people=';'.join(self.d.ids[p] for p in train),test_people=';'.join(self.d.ids[p] for p in test),chosen=config,C=CONFIGS[config][0],class_weight=str(CONFIGS[config][1])))
            if nested and (fold+1)%7==0:print('participant',scope,fold+1,flush=True)
        return rows,choices

def main():
    rows=[];choices=[];inner=[];fits=0;start=time.monotonic()
    for kind,constructor,families in [
      ('numeric',Data,['text','audio','fusion','question_text','question_fusion','question_fusion_activity','question_fusion_temporal5']),
      ('length',LengthData,['q_text_length','q_text_length_noanswer','q_text_length_audio']),
      ('sparse',SparseData,['q_tfidf','q_tfidf_audio'])]:
        d=constructor();e=ParticipantEvaluator(d)
        for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
            for nested in [False,True]:
                rr,cc=e.evaluate_person(scope,families,nested);rows+=rr;choices+=cc
        inner+=e.inner;fits+=e.fit_count;print('participant target done',kind,time.monotonic()-start,flush=True)
    p=pd.DataFrame(rows);metrics=[]
    for keys,z in p.groupby(['scope','stage','family']):metrics.append(dict(zip(['scope','stage','family'],keys),**metric([LABELS.index(x) for x in z.truth],[LABELS.index(x) for x in z.predicted])))
    csv_new('participant/predictions.csv',p);csv_new('participant/metrics.csv',metrics);csv_new('participant/choices.csv',choices);csv_new('participant/inner_scores.csv',inner)
    # The three fixed legacy predictions must reproduce known counts, otherwise abort the claim.
    expected={'old20_LOPO':{'text':9,'fusion':17},'all28_LOPO':{'text':14,'fusion':23},'old20_to_new8':{'text':6,'fusion':4}}
    for scope,modes in expected.items():
        for family,count in modes.items():
            actual=next(r['correct'] for r in metrics if r['scope']==scope and r['stage']=='fixed' and r['family']==family)
            assert actual==count,(scope,family,actual,count)
    json_new('participant/validation.json',dict(reproduces_legacy_counts=True,expected=expected,fits=fits,seconds=time.monotonic()-start,
      warning='Original participant paper-test target, not the new answer-content target. Added8 already inspected.'))
    print(pd.DataFrame(metrics).query("scope=='old20_to_new8'")[['stage','family','correct','n','macro_f1']].to_string(index=False))
if __name__=='__main__':main()
