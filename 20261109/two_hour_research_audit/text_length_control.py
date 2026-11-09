from common import *
import re

class LengthData(Data):
    def __init__(self):
        super().__init__()
        self.length=np.array([len(re.sub(r'\s+','',str(t))) for t in self.frame.transcript_original])
        self.noanswer=np.array([bool(re.search(r'分から|わから|わかん|覚えて.{0,3}(ない|ません)|忘れ|知りません',str(t))) for t in self.frame.transcript_original],float)
    def inputs(self,train,family):
        tr=self.rows(train);base=np.c_[self.Q,self.text,np.log1p(self.length)]
        if family=='q_text_length':return base
        if family=='q_text_length_noanswer':return np.c_[base,self.noanswer]
        if family=='q_text_length_audio':return np.c_[base,a.r.prep(self.v,tr)]
        if family=='q_text_length_audio_activity':return np.c_[base,a.r.prep(self.v,tr),self.center(np.log1p(self.S),tr)]
        if family=='q_text_length_noanswer_audio_activity':return np.c_[base,self.noanswer,a.r.prep(self.v,tr),self.center(np.log1p(self.S),tr)]
        raise ValueError(family)

def main():
    d=LengthData();e=Evaluator(d,d.y);rows=[];choices=[]
    families=['q_text_length','q_text_length_noanswer','q_text_length_audio','q_text_length_audio_activity','q_text_length_noanswer_audio_activity']
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for nested in [False,True]:
            rr,cc=e.evaluate(scope,families,nested);rows+=rr;choices+=cc
    p=pd.DataFrame(rows);metrics=[]
    for keys,g in p.groupby(['scope','stage','family']):metrics.append(dict(zip(['scope','stage','family'],keys),**metric([LABELS.index(x) for x in g.truth],[LABELS.index(x) for x in g.predicted])))
    csv_new('text_length/predictions.csv',p);csv_new('text_length/metrics.csv',metrics);csv_new('text_length/choices.csv',choices);csv_new('text_length/inner_scores.csv',e.inner)
    csv_new('text_length/input_features.csv',d.frame[['participant_id','question_id']].assign(character_count=d.length,noanswer_phrase_present=d.noanswer,activity_seconds=d.S))
    print(pd.DataFrame(metrics)[['scope','stage','family','correct','n','macro_f1']].to_string(index=False))
if __name__=='__main__':main()
