"""Paired random subject holdouts for all7 nonempty subsets of frozen audio3."""
from pathlib import Path
import os,sys,json,time,argparse,itertools,importlib.util,warnings,hashlib
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
os.environ['GRANULARITY_OUTPUT_DIR']=str(HERE);os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'20261112/hierarchical_class_granularity'))
import experiment as ex
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
LABELS=ex.LABELS;SCHEMES=['weighted_all28','original','weighted_train_only'];G={}
NAMES=['発声待ち時間','平均連続発話時間','内部発話割合']
SUBSETS=[tuple(s) for n in [1,2,3] for s in itertools.combinations(range(3),n)]
MODELS=[('text',(), 'テキストのみ')]+[(mode+'_' + ''.join(str(i) for i in sub),sub,('音声のみ' if mode=='audio' else 'テキスト＋音声')+'：'+'＋'.join(NAMES[i] for i in sub)) for sub in SUBSETS for mode in ['audio','fusion']]
SEED=2026112301

def new(name):
    p=HERE/name;p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    return p
def csvnew(name,df):
    with new(name).open('x',encoding='utf-8-sig',newline='') as f:pd.DataFrame(df).to_csv(f,index=False)
def jsonnew(name,obj):
    with new(name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def init():
    d=ex.Data();sc=pd.read_csv(ROOT/'20261112/item_difficulty_weighting/再採点_全28名.csv').set_index('participant_id').loc[d.ids]
    assert np.allclose(d.scores,sc['元点数'])
    X=sc[[f'問{j}_正誤' for j in range(1,26)]].to_numpy()
    w=1/((X.sum(0)+1)/30);score=X@(100*w/w.sum());assert np.allclose(score,sc['再採点点数'])
    assert list(ex.a.r.F)==['response_onset_latency_seconds','continuous_speech_mean_seconds','internal_speech_ratio']
    G.update(d=d,weighted=np.searchsorted([36.,56.],score,side='right'),X=X,weighted_score=score)

def aggregate(raw,n):
    p=raw.reshape(n,6,3);s=np.sort(p,axis=2);w=np.maximum(s[:,:,-1]-s[:,:,-2],.05);w/=w.sum(1,keepdims=True)
    return np.einsum('ijk,ij->ik',p,w),w

def job(task):
    scope,trial,tr,te=task;d=G['d'];t0=time.monotonic();ix=d.rows(tr);tx=np.concatenate([d.person_rows[i] for i in te])
    # Component-wise imputation and scaling make the selected-column projection exact.
    text=d.matrix(tr,'text');audio=d.matrix(tr,'audio');fusion=d.matrix(tr,'fusion')
    assert np.allclose(fusion[:,:2],text) and np.allclose(fusion[:,2:],audio)
    sample=G['X'][list(tr)];w=1/((sample.sum(0)+1)/(len(tr)+2));score=G['X']@(100*w/w.sum())
    ys=[G['weighted'],d.coarse,np.searchsorted([36.,56.],score,side='right')]
    out=np.zeros((3,15,len(te),3));iters=np.zeros((3,15),int);fit_count=0;cache={};counts=[];majority=[]
    truth=np.array([y[list(te)] for y in ys])
    for k,y in enumerate(ys):
        yc=y[d.who[ix]];cc=np.bincount(yc,minlength=3);present=np.flatnonzero(cc);counts.append((cc//6).tolist());majority.append(int(cc.argmax()))
        sw=len(ix)/(len(present)*cc[yc]);assert np.isclose(sw.sum(),len(ix))
        for j,(name,sub,label) in enumerate(MODELS):
            key=(j,tuple(y[list(tr)]))
            if key in cache:out[k,j],iters[k,j]=cache[key];continue
            xx=text if name=='text' else audio[:,sub] if name.startswith('audio') else np.c_[text,audio[:,sub]]
            assert xx.ndim==2 and xx.shape[1]==(2 if name=='text' else len(sub)+(2 if name.startswith('fusion') else 0))
            if len(present)==1:
                prob=np.zeros((len(tx),3));prob[:,present[0]]=1;nit=0
            else:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always',ConvergenceWarning)
                    model=ex.classifier(.1,None).fit(xx[ix],yc,sample_weight=sw)
                if any(issubclass(z.category,ConvergenceWarning) for z in caught):raise RuntimeError((scope,trial,k,name,'nonconvergence'))
                prob=np.zeros((len(tx),3));prob[:,model.classes_]=model.predict_proba(xx[tx]);nit=int(model.n_iter_.max())
            pooled,weights=aggregate(prob,len(te));out[k,j]=pooled;iters[k,j]=nit;cache[key]=(pooled,nit);fit_count+=1
    d.matrices.clear()
    assert np.isfinite(out).all() and np.allclose(out.sum(-1),1)
    return dict(scope=scope,trial=trial,te=te,tr=tr,truth=truth,prob=out,iterations=iters,counts=counts,majority=majority,fit_count=fit_count,seconds=time.monotonic()-t0)

def splits(ntr,ntest,N,rng):
    if ntest==1:tests=[(int(i),) for i in rng.permutation(28)]
    else:
        seen=set();tests=[]
        while len(tests)<N:
            te=tuple(sorted(int(i) for i in rng.choice(28,ntest,replace=False)))
            if te not in seen:seen.add(te);tests.append(te)
    assert len(tests)==len(set(tests))
    return [(f'train{ntr}_test{ntest}',i+1,tuple(p for p in range(28) if p not in te),te) for i,te in enumerate(tests)]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--trials',type=int,default=1000);ap.add_argument('--workers',type=int,default=6);args=ap.parse_args();start=time.monotonic();init();d=G['d']
    assert 1<=args.trials<=3276
    rng=np.random.default_rng(SEED);tasks=splits(22,6,args.trials,rng)+splits(25,3,args.trials,rng)+splits(27,1,28,rng)
    paths={ROOT/'20261112/item_difficulty_weighting/再採点_全28名.csv',ROOT/'20261028/extended_vad_search/energy_cache.npz',ROOT/'20261028/extended_vad_search/recording_map.csv',ROOT/'20261028/extended_vad_search/input_snapshot.csv',ROOT/'20261112/hierarchical_class_granularity/experiment.py',ROOT/'20261028/extended_vad_search/run.py'}
    prior=pd.read_csv(ROOT/'20261112/hierarchical_class_granularity/protected_before.csv')
    paths.update(Path(s) for s in prior.path if Path(s).exists())
    protected=[dict(path=str(p),sha256=ex.sha(p)) for p in sorted(paths)];csvnew('protected_before.csv',protected)
    protocol=dict(date='2026-11-23',seed=SEED,split_counts=[args.trials,args.trials,28],workers=args.workers,
        randomization='Uniform distinct subject test subsets, not stratified or selected by outcome; 27/1 exhausts all28 test subjects in random order',
        paired='Every15 conditions and all3 scoring schemes use exactly the same split; all6 answers of each subject stay together',
        subsets=[dict(model=n,indices=s,label=l) for n,s,l in MODELS],schemes=SCHEMES,
        primary='Fixed all28-derived difficulty-weighted scores, 36 and56 thresholds. Descriptive corpus-conditioned evaluation; weight construction has used all28 test outcomes.',
        secondary='Original formal score4*correct; strict sensitivity recomputes item weights only from training subjects and uses common resulting rubric on train/test.',
        frozen='RMS energy VAD priorWIN: alpha.425 cap25 shift1 gap.20 min.08. Raw cached features reused, not re-extracted or retuned.',
        prep='Train-only stabilized baseline relative change, epsilon=max(.1*median(abs(train_baseline)),.001), question medians, median imputation, RobustScaler.',
        baseline='Each evaluated participant uses own available baseline; no evaluated participant contributes to fitted floor/centering/scaling.',
        classifier='Multinomial L2 logistic regression C=.1, sample class balanced among classes present in training, maxiter3000 random_state42.',
        aggregation='Six answer probabilities weighted by max(top1-top2,.05), normalized perperson; highest pooled class wins.',
        missing_class='Full3 probabilities; unlearned class0; constant predictor when only1 present class. No split discarded.',
        rank='Report every combination; any maximum is exploratory, not nested-selected generalization accuracy.',
        uncertainty='95% central range across splits is split variation, not a confidence interval; repeated test events are not independent subjects.',
        omissions='No question/answer label training; no new classifier search; no raw participant names in reports; no API, DB, new ASR.')
    jsonnew('protocol.json',protocol)
    csvnew('participant_labels.csv',[dict(participant_id=p,cohort=d.cohort[i],original_score=d.scores[i],original_label=LABELS[d.coarse[i]],weighted_score=G['weighted_score'][i],weighted_label=LABELS[G['weighted'][i]]) for i,p in enumerate(d.ids)])
    csvnew('splits.csv',[dict(scope=s,trial=i,train_ids=';'.join(d.ids[j] for j in tr),test_ids=';'.join(d.ids[j] for j in te)) for s,i,tr,te in tasks])
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=init) as pool:
        for i,r in enumerate(pool.map(job,tasks,chunksize=10),1):
            results.append(r)
            if i%100==0 or i==len(tasks):print('FOLDS',i,'/',len(tasks),'seconds',round(time.monotonic()-start,1),flush=True)
    fits=0;runtime=[]
    for scope in ['train22_test6','train25_test3','train27_test1']:
        z=[r for r in results if r['scope']==scope];pp=np.array([r['prob'] for r in z]);yy=np.array([r['truth'] for r in z]);te=np.array([r['te'] for r in z]);tr=np.array([r['tr'] for r in z])
        with new(f'{scope}_predictions.npz').open('xb') as f:
            np.savez_compressed(f,probabilities=pp,truth=yy,test_people=te,train_people=tr,person_ids=np.array(d.ids),schemes=np.array(SCHEMES),models=np.array([m[0] for m in MODELS]),
                iterations=np.array([r['iterations'] for r in z]),training_class_counts=np.array([r['counts'] for r in z]),majority=np.array([r['majority'] for r in z]))
        fits+=sum(r['fit_count'] for r in z);runtime.append(dict(scope=scope,folds=len(z),actual_fits=sum(r['fit_count'] for r in z),summed_worker_seconds=sum(r['seconds'] for r in z)))
    assert all(ex.sha(r['path'])==r['sha256'] for r in protected)
    jsonnew('training_validation.json',dict(subject_disjoint=all(not set(r['tr'])&set(r['te']) for r in results),unique_splits_each_scope=True,
        n_conditions=15,n_audio_subsets=7,all_converged=True,all_probabilities_valid=True,all_source_hashes_unchanged=len(protected),
        actual_fits=fits,maximum_iterations=max(int(r['iterations'].max()) for r in results),total_seconds=time.monotonic()-start,per_scope=runtime))
    print('DONE',fits,'fits',round(time.monotonic()-start,1),'seconds',flush=True)

if __name__=='__main__':main()
