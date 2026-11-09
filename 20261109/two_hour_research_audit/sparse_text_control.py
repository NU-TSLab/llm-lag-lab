from common import *
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction.text import TfidfVectorizer

class SparseData(Data):
    def __init__(self):super().__init__();self.tfidf={}
    def matrix(self,train,family):
        key=(tuple(sorted(train)),family)
        if key not in self.scaled:
            tkey=tuple(sorted(train));tr=self.rows(train)
            if tkey not in self.tfidf:
                vector=TfidfVectorizer(analyzer='char',ngram_range=(2,3),min_df=2,max_features=1000,sublinear_tf=True)
                vector.fit(self.frame.transcript_original.iloc[tr]);self.tfidf[tkey]=vector.transform(self.frame.transcript_original)
            text=self.tfidf[tkey];parts=[csr_matrix(self.Q),text]
            if family=='q_tfidf_audio':
                x=a.r.prep(self.v,tr);parts.append(csr_matrix(make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(x[tr]).transform(x)))
            assert family in ['q_tfidf','q_tfidf_audio'];self.scaled[key]=hstack(parts,format='csr')
        return self.scaled[key]

def main():
    d=SparseData();e=Evaluator(d,d.y);rows=[];choices=[];start=time.monotonic()
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for nested in [False,True]:
            rr,cc=e.evaluate(scope,['q_tfidf','q_tfidf_audio'],nested);rows+=rr;choices+=cc
    p=pd.DataFrame(rows);metrics=[]
    for keys,g in p.groupby(['scope','stage','family']):metrics.append(dict(zip(['scope','stage','family'],keys),**metric([LABELS.index(x) for x in g.truth],[LABELS.index(x) for x in g.predicted])))
    csv_new('text_control/predictions.csv',p);csv_new('text_control/metrics.csv',metrics);csv_new('text_control/choices.csv',choices);csv_new('text_control/inner_scores.csv',e.inner)
    json_new('text_control/validation.json',dict(vocabulary_fitted_on_training_only=True,no_grade_reasons_in_input=True,external_inference=False,models_overwritten=False,fits=e.fit_count,seconds=round(time.monotonic()-start,2)))
    print(pd.DataFrame(metrics)[['scope','stage','family','correct','n','macro_f1']].to_string(index=False))
if __name__=='__main__':main()
