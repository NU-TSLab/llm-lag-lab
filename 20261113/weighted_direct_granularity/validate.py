"""Direct K-class classification of difficulty-weighted scores; no merge to three."""
import os,sys,time,json,warnings,argparse
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];SRC=ROOT/'20261112/item_difficulty_weighting'
os.environ['GRANULARITY_OUTPUT_DIR']=str(OUT)
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
sys.path.insert(0,str(ROOT/'20261112/hierarchical_class_granularity'))
from experiment import Data,classifier,sha
from sklearn.exceptions import ConvergenceWarning
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

EDGES={3:[36.,56.],4:[36.,44.,56.],5:[28.,36.,44.,56.]}
SCHEMES=['weighted_all28','weighted_train_only']
MODELS=['text','audio3','fusion3','ratio','fusion_ratio']
G={}


def exclusive(name):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    return p
def csvnew(name,rows):
    with exclusive(name).open('x',encoding='utf-8-sig',newline='') as f:pd.DataFrame(rows).to_csv(f,index=False)
def jsonnew(name,obj):
    with exclusive(name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def mdnew(name,text):
    with exclusive(name).open('x',encoding='utf-8') as f:f.write(text)


def initialize(scope):
    d=Data();source=np.load(SRC/f'{scope}_predictions_ratio_final.npz')
    old=np.load(ROOT/'20261112/repeated_holdout22_6/predictions_and_models.npz')
    if scope=='LOPO28':
        te=source['test_people'];tr=np.array([[i for i in range(28) if i not in tt] for tt in te])
    else:te=old['test_people'];tr=old['train_people']
    assert list(source['person_ids'])==d.ids and np.array_equal(source['test_people'],te)
    from experiment import a
    j=list(a.r.F).index('internal_speech_ratio')
    G.update(d=d,scope=scope,test=te,train=tr,scores=source['all_scores'][:,[1,2]],
             reference=source['probabilities'][:,[1,2]],ratio_index=j)


def aggregate(raw,nte,k):
    pp=raw.reshape(nte,6,k);ordered=np.sort(pp,axis=2);w=np.maximum(ordered[:,:,-1]-ordered[:,:,-2],.05);w/=w.sum(1,keepdims=True)
    q=np.sum(w[:,:,None]*pp,axis=1);assert np.allclose(q.sum(1),1)
    return q


def fit_predict(X,trrows,terows,y):
    target=y[G['d'].who[trrows]];kmax=int(target.max())+1;counts=np.bincount(target,minlength=kmax)
    present=np.flatnonzero(counts);weight=len(target)/(len(present)*counts[target])
    if len(present)==1:return np.ones((len(terows),1)),present,0,True
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        clf=classifier(.1,None).fit(X[trrows],target,sample_weight=weight)
    return clf.predict_proba(X[terows]),clf.classes_,int(clf.n_iter_.max()),not any(issubclass(w.category,ConvergenceWarning) for w in caught)


def batch(indices):
    d=G['d'];n=len(indices);nte=G['test'].shape[1]
    p=np.zeros((n,2,3,5,nte,5));truth=np.zeros((n,2,3,nte),int);support=np.zeros((n,2,3,5),int)
    all_labels=np.zeros((n,2,3,28),int);majority=np.zeros((n,2,3),int);unseen=np.zeros((n,2,3,nte),bool)
    fits=0;reuse=0;maxiter=0
    for b,index in enumerate(indices):
        tr=tuple(G['train'][index]);te=tuple(G['test'][index]);assert not set(tr)&set(te)
        trrows=d.rows(tr);terows=np.concatenate([d.person_rows[i] for i in te]);j=G['ratio_index']
        tx=d.matrix(tr,'text');au=d.matrix(tr,'audio');fu=d.matrix(tr,'fusion')
        matrices=[tx,au,fu,au[:,[j]],np.c_[tx,au[:,[j]]]];cache={}
        for s in range(2):
            scores=G['scores'][index,s]
            for ki,k in enumerate([3,4,5]):
                y=np.searchsorted(EDGES[k],scores,side='right');all_labels[b,s,ki]=y;truth[b,s,ki]=y[list(te)]
                counts=np.bincount(y[list(tr)],minlength=k);support[b,s,ki,:k]=counts;majority[b,s,ki]=counts.argmax();unseen[b,s,ki]=counts[truth[b,s,ki]]==0
                for f,X in enumerate(matrices):
                    key=(k,f,tuple(y[list(tr)]))
                    if key in cache:p[b,s,ki,f,:nte,:k]=cache[key];reuse+=1;continue
                    if k==3:q=G['reference'][index,s,f]
                    else:
                        raw,classes,nit,ok=fit_predict(X,trrows,terows,y);assert ok
                        full=np.zeros((len(terows),k));full[:,classes]=raw;q=aggregate(full,nte,k)
                        fits+=1;maxiter=max(maxiter,nit)
                    p[b,s,ki,f,:,:k]=q;cache[key]=q
        d.matrices.clear()
    return dict(indices=np.array(indices),probabilities=p,truth=truth,training_support=support,all_labels=all_labels,
        majority_prediction=majority,test_unseen_training_class=unseen,fits=fits,reuse=reuse,maxiter=maxiter)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=12);args=parser.parse_args();started=time.monotonic()
    metadata=pd.read_csv(SRC/'再採点_全28名.csv');assert json.loads((SRC/'protocol_final.json').read_text())['single_feature']=='internal_speech_ratio'
    sources=[SRC/'再採点_全28名.csv',SRC/'LOPO28_predictions_ratio_final.npz',SRC/'holdout22_6_predictions_ratio_final.npz',ROOT/'テスト採点.xlsx']
    hashes={str(p):sha(p) for p in sources};csvnew('source_hashes.csv',[dict(path=p,sha256=h) for p,h in hashes.items()])
    jsonnew('protocol.json',dict(task='Direct K-class prediction of previously difficulty-weighted score; NO mapping to3',
        k_values=[3,4,5],boundaries=EDGES,boundary_choice='Same boundaries as prior direct granularity experiment; not equal-width or score-optimized',
        schemes=SCHEMES,models=MODELS,primary='All28-fixed scoring; training-only score definition as separate sensitivity',
        classifier='multinomial logistic regression L2 C=.1; equal class mass among present training classes, maxiter3000',
        single_audio='internal speech ratio, same baseline/question/scaler correction as three-audio model',
        aggregation='K-class top2-margin probability pooling, floor .05, normalized across six answers',
        trials=20000,workers=args.workers,split='same20k saved random22/6 partitions, no redraw, no best-trial selection',
        missing_classes='Unseen training class probability0; constant predictor if only one class present',
        caution='Different K changes truth and difficulty; balanced weighting also changes original-parent emphasis. Not new independent data.'))
    labels=[]
    for _,r in metadata.iterrows():
        row=dict(participant_id=r.participant_id,参加者ID=r['参加者ID'],score=r['再採点点数'])
        for k in EDGES:row[f'label{k}']=int(np.searchsorted(EDGES[k],r['再採点点数'],side='right'))
        labels.append(row)
    csvnew('再採点得点_3_4_5分類ラベル.csv',labels)
    distributions=[]
    for k in EDGES:
        label=np.array([r[f'label{k}'] for r in labels])
        for scope,mask in [('all28',np.ones(28,bool)),('old20',metadata.cohort.to_numpy()=='old20'),('new8',metadata.cohort.to_numpy()=='new8')]:
            distributions.append(dict(k=k,scope=scope,boundaries=json.dumps(EDGES[k]),counts=json.dumps(np.bincount(label[mask],minlength=k).tolist())))
    csvnew('label_distributions.csv',distributions);times=[]
    for scope,n,nte in [('LOPO28',28,1),('holdout22_6',20000,6)]:
        t0=time.monotonic();arrays=dict(probabilities=np.zeros((n,2,3,5,nte,5)),truth=np.zeros((n,2,3,nte),int),
            training_support=np.zeros((n,2,3,5),int),all_labels=np.zeros((n,2,3,28),int),majority_prediction=np.zeros((n,2,3),int),test_unseen_training_class=np.zeros((n,2,3,nte),bool))
        tasks=[list(range(i,min(i+100,n))) for i in range(0,n,100)];fits=reuse=maxiter=done=0
        with ProcessPoolExecutor(max_workers=min(args.workers,len(tasks)),mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(scope,)) as pool:
            for r in pool.map(batch,tasks):
                ix=r['indices']
                for key in arrays:arrays[key][ix]=r[key]
                fits+=r['fits'];reuse+=r['reuse'];maxiter=max(maxiter,r['maxiter']);done+=len(ix)
                if done%2000==0 or done==n:print(scope,done,'/',n,'newfits',fits,'seconds',round(time.monotonic()-t0,1),flush=True)
        source=np.load(SRC/f'{scope}_predictions_ratio_final.npz');assert np.allclose(arrays['probabilities'][:,:,0,:,:,:3],source['probabilities'][:,[1,2]])
        with exclusive(f'{scope}_direct_predictions.npz').open('xb') as f:
            np.savez_compressed(f,**arrays,test_people=source['test_people'],person_ids=source['person_ids'],models=np.array(MODELS),schemes=np.array(SCHEMES))
        times.append(dict(scope=scope,folds=n,actual_new_fits=fits,cached_fits=reuse,max_iterations=maxiter,seconds=time.monotonic()-t0))
    for p,h in hashes.items():assert sha(p)==h
    jsonnew('training_validation.json',dict(all_converged=True,k3_probabilities_identical_to_previous=True,source_files_unchanged=True,
        no_original_labels_modified=True,train_test_disjoint=True,all_probabilities_normalized=True))
    jsonnew('timing.json',dict(scopes=times,total_seconds=time.monotonic()-started))
    print('COMPLETE',times,flush=True)


if __name__=='__main__':main()
