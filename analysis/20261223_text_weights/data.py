from pathlib import Path
import sys,os,unicodedata,json
import numpy as np
import pandas as pd
from fractions import Fraction as F
from sklearn.metrics import confusion_matrix
os.umask(0o077)
H=Path(__file__).resolve().parent
A=H.parent
O=A/'20261214_main_level_2'
sys.path[:0]=[str(A.parent),str(O),str(A/'20261212_evidence2')]
from compare import vote
from content import match_transcripts
orig=O/'tables'
lab=np.array(list('低中高'))
x=pd.read_csv(orig/'original_features.csv')
ids=x.participant_id.unique()
idx=['participant_id','question_id']
assert len(ids)==32 and list(zip(x.participant_id,x.question_id))==[(p,f'q{j}') for p in ids for j in range(1,7)]
def reference(name):
    return pd.read_csv(orig/name).query('cohort_size==32 and model=="original_features_60_40"').reset_index(drop=True)
ref=reference('predictions.csv')
assert np.array_equal(ref.participant_id,ids)
pts=ref.score.to_numpy(int)
y=np.digitize(pts,[36,56])
assert np.array_equal(ref.truth,lab[y])
ll0=pd.read_csv(A/'20261215_fusion_main_level_2/tables/llm_answers.csv')
assert x[idx].equals(ll0[idx]) and ll0.parsed.all()
old=ll0.pred.to_numpy(int)
base=vote(old,32)[0]
t0=pd.read_csv(A/'20261222_nine/tables/predictions.csv').query("mode=='text' and key=='text'")
assert np.array_equal(t0.id,ids) and np.array_equal(t0.pred,lab[base]) and np.array_equal(t0.truth,lab[y])
u=x[['sentence','vocab']].to_numpy(float)
s,v=np.rint(u.T*100).astype(int)
np.testing.assert_allclose(np.array([s,v]).T/100,u,rtol=0,atol=1e-9)
def arithmetic(w):
    d=w.denominator
    a=(s-v)*w.numerator+v*d
    return np.digitize(a,[100*d,200*d])
orig_a=arithmetic(F(3,5))
refa=reference('answer_predictions.csv')
assert refa[idx].equals(x[idx]) and np.array_equal(refa.pred,orig_a)
assert np.array_equal(lab[vote(orig_a,32)[0]],ref.prediction)
data=pd.read_csv(A/'20261222_refusal_fluency/tables/answers.csv')
assert np.array_equal(data.id,x.participant_id) and np.array_equal(data.q,x.question_id)
assert np.array_equal(data.score,np.repeat(pts,6)) and np.array_equal(data.vote,lab[old])
np.testing.assert_allclose(data[['sentence','vocab']],u)
texts=[]
for i,p,q,asr,human in match_transcripts():
    r=x.iloc[i]
    assert (i,p,q)==(len(texts),r.participant_id,r.question_id)
    t=human if r.source=='human' else asr
    assert sum(unicodedata.category(c)[0] in 'LN' for c in unicodedata.normalize('NFKC',t))==data.chars[i]
    texts.append(t)
assert len(texts)==192
if __name__=='__main__':
    print('LLM',sum(base==y),'formula',sum(vote(orig_a,32)[0]==y),'texts',len(texts),x.source.value_counts().to_dict())
