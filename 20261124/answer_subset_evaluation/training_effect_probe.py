"""Disentangle retraining on selected rows from re-estimating feature scales."""
from run import HERE,M,Q,SETS,SCOPES,shorten,excluded,pool,prepare,init
from summarize import metrics
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

GROUPS=(('audio',(0,1,2,4)),('fusion',(1,2,4,5)),('fusion',(1,2,3,4)))

def predict(x,ix,tx,k,te):
    y=M.G['weighted'][M.G['d'].who[ix]];counts=np.bincount(y,minlength=3);present=np.flatnonzero(counts)
    p=np.zeros((len(tx),3));w=len(ix)/(len(present)*counts[y])*(6/k)
    if len(present)==1:p[:,present]=1.
    else:
        model=M.old.ex.classifier(.1,None).fit(x[ix],y,sample_weight=w)
        p[:,model.classes_]=model.predict_proba(x[tx]);
    return pool(p.reshape(len(te),k,3))

def work(task):
    tr,te=task;ix6,_,x6=prepare(tr,te,Q);out=[]
    for f,q in GROUPS:
        ix,tx,x4=prepare(tr,te,q);a=x6[:,2:] if f=='audio' else x6;b=x4[:,2:] if f=='audio' else x4
        out.append(np.array([predict(a,ix,tx,len(q),te),predict(b,ix,tx,len(q),te)]))
    return np.array(out)

def main():
    rows=[];people=[]
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=init) as ex:
        for sc in SCOPES:
            with np.load(HERE/f'{sc}_predictions.npz') as z:p=z['probabilities'];te=z['test_people'];tr=z['train_people'];y=z['truth'];ids=z['person_ids']
            r=np.stack(list(ex.map(work,zip(tr,te),chunksize=12)))
            for k,(family,qs) in enumerate(GROUPS):
                f=1 if family=='audio' else 2;c=SETS.index(qs);base=p[:,0,0,f].argmax(-1)
                np.testing.assert_allclose(r[:,k,1],p[:,1,c,f],atol=1e-12)
                for name,value in [('6norm_6train_6answers',p[:,0,0,f]),('6norm_6train_4answers',p[:,0,c,f]),
                                   ('6norm_4train_4answers',r[:,k,0]),('4norm_4train_4answers',r[:,k,1])]:
                    pred=value.argmax(-1);rows.append(dict(scope=sc,model=family,omitted=excluded(qs),condition=name,**metrics(y,pred,base)))
                    if sc=='train27_test1':
                        for i in range(28):people.append(dict(scope=sc,model=family,omitted=excluded(qs),condition=name,id=ids[te[i,0]],truth=y[i,0],prediction=pred[i,0],baseline=base[i,0]))
    M.csv(HERE/'学習回答と尺度化の切り分け.csv',rows);M.csv(HERE/'学習回答と尺度化の切り分け_LOPO個人結果.csv',people)

if __name__=='__main__':main()
