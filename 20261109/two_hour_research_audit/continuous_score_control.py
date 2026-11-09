"""Continuous official paper score regression, with participant-level mean input and nested Ridge."""
from common import *
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

class ScoreStudy:
    def __init__(self):
        self.d=Data();spec=importlib.util.spec_from_file_location('readonly_paper_loader',ROOT/'20261023/oral_answer_paper_proxy/evaluate.py');paper=importlib.util.module_from_spec(spec);spec.loader.exec_module(paper)
        records,self.discrepancy=paper.load_paper();score={r['participant_id']:r['paper_score'] for r in records};self.y=np.array([score[p] for p in self.d.ids],float)
        self.matrices={};self.cache={};self.alphas=[.1,1.,10.,100.];self.fits=0
        official=np.where(self.y<36,0,np.where(self.y<56,1,2));existing=np.array([LABELS.index(x) for x in self.d.g['d'].groupby('participant_id').true_label.first().reindex(self.d.ids)])
        assert np.array_equal(official,existing),'Official workbook scores change current labels: do not proceed silently.'
    def x(self,train,family):
        key=(tuple(sorted(train)),family)
        if key not in self.matrices:
            # Per-answer speaker/Q correction remains fitted on training answers only.
            if family=='fusion_activity':raw=self.d.inputs(train,'question_fusion_activity')[:,6:]
            elif family=='audio_activity':raw=self.d.inputs(train,'question_fusion_activity')[:,8:]
            else:raw=self.d.inputs(train,family)
            persons=np.array([raw[self.d.person_rows[p]].mean(0) for p in range(28)])
            self.matrices[key]=make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(persons[list(train)]).transform(persons)
        return self.matrices[key]
    def predict(self,train,test,family,alpha):
        if family=='training_mean':return np.repeat(self.y[list(train)].mean(),len(test))
        key=(tuple(sorted(train)),family,alpha)
        if key not in self.cache:
            x=self.x(train,family);model=Ridge(alpha=alpha).fit(x[list(train)],self.y[list(train)]);self.cache[key]=np.clip(model.predict(x),0,100);self.fits+=1
        return self.cache[key][list(test)]
    def choose(self,train,family):
        if family=='training_mean':return 1.
        scores=[]
        for alpha in self.alphas:
            pp=[];yy=[]
            for person in train:
                inner=tuple(i for i in train if i!=person);pp.append(self.predict(inner,[person],family,alpha)[0]);yy.append(self.y[person])
            err=np.array(pp)-yy;scores.append((float(np.mean(abs(err))),float(np.mean(err**2)),-alpha,alpha))
        return min(scores)[-1]

def main():
    s=ScoreStudy();rows=[];choices=[];families=['training_mean','text','audio','fusion','audio_activity','fusion_activity']
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for stage in ['fixed','nested']:
            for fold,(train,test) in enumerate(s.d.splits(scope)):
                for family in families:
                    alpha=s.choose(train,family) if stage=='nested' else 1.;p=s.predict(train,test,family,alpha)
                    choices.append(dict(scope=scope,stage=stage,fold=fold,family=family,alpha=alpha,train_people=';'.join(s.d.ids[i] for i in train),test_people=';'.join(s.d.ids[i] for i in test)))
                    for person,value in zip(test,p):rows.append(dict(scope=scope,stage=stage,family=family,participant_id=s.d.ids[person],cohort=s.d.cohort[person],score=s.y[person],prediction=float(value),residual=float(value-s.y[person]),alpha=alpha))
            print('continuous score completed',scope,stage,flush=True)
    frame=pd.DataFrame(rows);summary=[]
    for key,z in frame.groupby(['scope','stage','family']):
        err=z.prediction-z.score;rho=float(spearmanr(z.score,z.prediction).statistic) if z.prediction.nunique()>1 else np.nan
        summary.append(dict(zip(['scope','stage','family'],key),n=len(z),mae_points=float(abs(err).mean()),rmse_points=float(np.sqrt(np.mean(err**2))),spearman_rho=rho,r2=float(1-np.sum(err**2)/np.sum((z.score-z.score.mean())**2))))
    csv_new('score_regression/predictions.csv',frame);csv_new('score_regression/metrics.csv',summary);csv_new('score_regression/choices.csv',choices)
    csv_new('score_regression/official_scores.csv',pd.DataFrame(dict(participant_id=s.d.ids,cohort=s.d.cohort,official_score=s.y)))
    json_new('score_regression/validation.json',dict(workbook_sheet='★考慮無し',n_people=28,score_discrepancies=s.discrepancy,all_existing_classes_match_official_score_cutoffs=True,fits=s.fits,
      specification='Mean of six corrected answer features -> training-person imputation+RobustScaler -> Ridge. Alpha .1/1/10/100 chosen by training-person LOPO MAE, then MSE, stronger regularization. Predictions bounded0..100.',
      caution='Continuous-score auxiliary target; not an independent confirmatory test or replacement of three-class labels. Added8 score range28..52 is narrow.'))
    print(pd.DataFrame(summary).query("stage=='nested'").to_string(index=False))
if __name__=='__main__':main()
