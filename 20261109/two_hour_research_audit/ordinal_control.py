from common import *

class OrdinalEvaluator(Evaluator):
    def prob(self,train,test,family,config):
        assert not set(train)&set(test)
        key=(tuple(sorted(train)),family,config)
        if key not in self.cache:
            x=self.d.matrix(train,family);tr=self.d.rows(train);c,w=CONFIGS[config];cumulative=[]
            for threshold in [0,1]:
                yy=(self.y[tr]>threshold).astype(int);clf=classifier(c,w).fit(x[tr],yy)
                assert list(clf.classes_)==[0,1] and clf.n_iter_.max()<3000
                cumulative.append(clf.predict_proba(x)[:,1]);self.fit_count+=1
            lower,upper=cumulative;cross=upper>lower;average=(lower+upper)/2
            lower=np.where(cross,average,lower);upper=np.where(cross,average,upper)
            p=np.c_[1-lower,lower-upper,upper];assert p.min()>=0 and np.allclose(p.sum(1),1)
            self.cache[key]=p
        return self.cache[key][self.d.rows(test)]

def main():
    d=Data();e=OrdinalEvaluator(d,d.y);rows=[];choices=[]
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for nested in [False,True]:
            rr,cc=e.evaluate(scope,['question_text','question_fusion','question_fusion_temporal5'],nested);rows+=rr;choices+=cc
    p=pd.DataFrame(rows);metrics=[]
    for keys,g in p.groupby(['scope','stage','family']):metrics.append(dict(zip(['scope','stage','family'],keys),**metric([LABELS.index(x) for x in g.truth],[LABELS.index(x) for x in g.predicted])))
    csv_new('ordinal/predictions.csv',p);csv_new('ordinal/metrics.csv',metrics);csv_new('ordinal/choices.csv',choices);csv_new('ordinal/inner_scores.csv',e.inner)
    json_new('ordinal/validation.json',dict(binary_thresholds=[0,1],monotonic_projection='pool violating two cumulative probabilities to their average',estimator='two independent LR models, not full proportional-odds maximum likelihood',binary_fits=e.fit_count))
    print(pd.DataFrame(metrics)[['scope','stage','family','correct','n','macro_f1']].to_string(index=False))
if __name__=='__main__':main()
