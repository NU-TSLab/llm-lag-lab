from common import *

class DetectorData(Data):
    def __init__(self):
        super().__init__();f=pd.read_csv(ROOT/'20261109/fixed_vad_classification_comparison/recording_features.csv')
        self.rv=f[f.condition=='rvad_native'].sort_values('recording')[a.r.F].to_numpy();assert self.rv.shape==(196,3)
    def inputs(self,train,family):
        if not family.endswith('_rvad'):return super().inputs(train,family)
        tr=self.rows(train);v=self.rv;answer=v[self.g['aidx']];normal=v[self.g['nidx']]
        floor=np.maximum(np.nanmedian(abs(normal[tr]),axis=0)*.1,.001);x=(answer-normal)/(abs(normal)+floor)
        for q in range(6):x[self.q==q]-=np.nanmedian(x[tr[self.q[tr]==q]],axis=0)
        if family=='audio_rvad':return x
        if family=='fusion_rvad':return np.c_[self.text,x]
        if family=='question_audio_rvad':return np.c_[self.Q,x]
        if family=='question_fusion_rvad':return np.c_[self.Q,self.text,x]
        raise ValueError(family)

def main():
    d=DetectorData();e=Evaluator(d,d.y);families=['audio_rvad','fusion_rvad','question_audio_rvad','question_fusion_rvad'];rows=[];choices=[]
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for nested in [False,True]:
            rr,cc=e.evaluate(scope,families,nested);rows+=rr;choices+=cc
    p=pd.DataFrame(rows);metrics=[]
    for keys,g in p.groupby(['scope','stage','family']):metrics.append(dict(zip(['scope','stage','family'],keys),**metric([LABELS.index(x) for x in g.truth],[LABELS.index(x) for x in g.predicted])))
    csv_new('detector/predictions.csv',p);csv_new('detector/metrics.csv',metrics);csv_new('detector/choices.csv',choices);csv_new('detector/inner_scores.csv',e.inner)
    print(pd.DataFrame(metrics)[['scope','stage','family','correct','n','macro_f1']].to_string(index=False))
if __name__=='__main__':main()
