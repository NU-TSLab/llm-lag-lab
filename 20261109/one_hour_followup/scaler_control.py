"""Separate participant-mean training from the change in where RobustScaler is fitted."""
from study import *
from run_feature_unit import UnitEngine

class AnswerScaleMeanEngine(UnitEngine):
    def matrix(self,train,family,representation):
        assert representation=='person_mean_answer_scale'
        key=(tuple(sorted(train)),family,representation)
        if key not in self.matrices:
            answer_scaled=self.d.matrix(train,family)
            self.matrices[key]=np.array([answer_scaled[self.d.person_rows[p]].mean(0) for p in range(28)])
        return self.matrices[key]

def main():
    d=FollowData();e=AnswerScaleMeanEngine(d);rows=[];choices=[];rep='person_mean_answer_scale'
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for fold,(train,test) in enumerate(d.splits(scope)):
            for family in ['text','audio','fusion','fusion_activity']:
                best,scores=e.choose(train,family,rep);choices.append(dict(scope=scope,fold=fold,family=family,representation=rep,config=best['config'],inner_f1=best['macro_f1']))
                for stage,config in [('fixed',0),('nested',best['config'])]:
                    for person,p in zip(test,e.predict(train,test,family,rep,config)):
                        rows.append(dict(scope=scope,stage=stage,family=family,representation=rep,participant_id=d.ids[person],truth=LABELS[e.py[person]],predicted=LABELS[p.argmax()],p_low=p[0],p_mid=p[1],p_high=p[2],config=config))
    f=pd.DataFrame(rows);metrics=[]
    for key,z in f.groupby(['scope','stage','family']):
        y=np.array([LABELS.index(v) for v in z.truth]);p=z[['p_low','p_mid','p_high']].to_numpy();metrics.append(dict(zip(['scope','stage','family'],key),**metric(y,p.argmax(1)),**probabilistic_metrics(y,p)))
    csv_new('scaler/predictions.csv',f);csv_new('scaler/metrics.csv',metrics);csv_new('scaler/choices.csv',choices)
    json_new('scaler/validation.json',dict(base_fits=e.fits,specification='Fit imputation+RobustScaler on training answers, average scaled features per person, train person LR with weight6. C/weight chosen in training-person LOPO.'))
    print(pd.DataFrame(metrics).query("scope=='old20_to_new8'")[['stage','family','correct','n','macro_f1']].to_string(index=False))
if __name__=='__main__':main()
