"""Train-only subset-choice diagnostic for the audio-only comparison."""
from run import HERE,M,SETS,Q,MODES,excluded,shorten,init,refit,pool
from summarize import metrics
import itertools,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

def item(te):
    te=np.array(te);tr=np.setdiff1d(np.arange(28),te);pr=refit(tr,te,Q,('audio',))[0]
    p=np.array([[pool(pr[:,q,:]) for q in SETS],[pool(pr)]+[pool(refit(tr,te,q,('audio',))[0]) for q in SETS[1:]]])
    return p.argmax(-1)

def main():
    init();pairs=list(itertools.combinations(range(28),2));look={v:j for j,v in enumerate(pairs)}
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=init) as ex:pp=np.stack(list(ex.map(item,pairs,chunksize=5)))
    with np.load(HERE/'train27_test1_predictions.npz') as z:
        outer=z['probabilities'][:,:,:,1,0].argmax(-1);te=z['test_people'].ravel();ids=z['person_ids']
    y=M.G['weighted'];rows=[]
    for trial,h in enumerate(te):
        tr=np.setdiff1d(np.arange(28),h);v=np.stack([pp[look[tuple(sorted((h,i)))],:,:,int(i>h)] for i in tr],axis=-1)
        for j,mode in enumerate(MODES):
            for size,no in [('all',range(22)),('five',range(1,7)),('four',range(7,22))]:
                for obj in ['macro','middle']:
                    def score(k):
                        a=f1_score(y[tr],v[j,k],labels=[0,1,2],average='macro',zero_division=0)
                        if obj=='macro':return a,len(SETS[k]),-k
                        b=f1_score(y[tr],v[j,k],labels=[1],average='macro',zero_division=0);return b,a,len(SETS[k]),-k
                    k=max(no,key=score);rows.append(dict(id=ids[h],mode=mode,size_policy=size,objective=obj,removed=excluded(SETS[k]),kept=shorten(SETS[k]),
                        truth=int(y[h]),prediction=int(outer[trial,j,k]),baseline=int(outer[trial,j,0])))
    d=pd.DataFrame(rows);M.csv(HERE/'音声のみ_学習側だけの設問選択_個人結果.csv',d)
    m=[]
    for (mode,size,obj),g in d.groupby(['mode','size_policy','objective']):
        assert g.id.nunique()==28
        m.append(dict(mode=mode,size_policy=size,objective=obj,**metrics(g.truth.to_numpy(),g.prediction.to_numpy(),g.baseline.to_numpy())))
    M.csv(HERE/'音声のみ_学習側だけの設問選択.csv',m)

if __name__=='__main__':main()
