"""Complete q1..q6 answer-subset ablation, with reused participant-level splits."""
from pathlib import Path
import argparse,importlib.util,itertools,json,os,sys,time,warnings
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];PREV=ROOT/'20261123/audio_middle_diagnostics'
sys.dont_write_bytecode=True
for e in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[e]='1'
sp=importlib.util.spec_from_file_location('middle_reader',PREV/'run.py');M=importlib.util.module_from_spec(sp);sp.loader.exec_module(M)
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix,f1_score
Q=tuple(range(6));SETS=[Q]+list(itertools.combinations(Q,5))+list(itertools.combinations(Q,4));FAMILIES=('text','audio','fusion');MODES=('fixed','refit');SCOPES=M.SCOPES

def shorten(q):return '+'.join('q'+str(i+1) for i in q) or '—'
def excluded(q):return shorten(i for i in Q if i not in q)

def init():
    M.init();warnings.simplefilter('error',ConvergenceWarning)
    assert np.array_equal(M.G['q'][M.G['rows']],np.tile(np.array(['q1','q2','q3','q4','q5','q6']),(28,1)))
    # The speaker baseline is the same recording/values for all six answers of a subject.
    b=M.G['b'][M.G['rows']];assert np.all(b==b[:,:1])

def pool(p):return M.pool(p,M.weight(p))

def prepare(tr,te,qs):
    ix=np.sort(M.G['rows'][tr][:,qs].ravel());tx=M.G['rows'][te][:,qs].ravel();g=M.G
    xt=g['t'];dif=g['diff'];absb=g['absb'];
    assert len(ix)==len(tr)*len(qs) and len(tx)==len(te)*len(qs) and not np.intersect1d(ix,tx).size
    floor=np.maximum(.1*np.median(g['absb'][ix],axis=0),.001)
    au=dif/(absb+floor)
    for q in qs:
        aq=g['q_indices'][q];train=aq[np.isin(aq,ix,assume_unique=True)]
        assert len(train)==len(tr)
        au[aq]-=np.median(au[train],axis=0)
    return ix,tx,np.c_[M.scaled(xt,ix)[0],M.scaled(au,ix)[0]]

def refit(tr,te,qs,families):
    ix,tx,xx=prepare(tr,te,qs);y=M.G['weighted'][M.G['d'].who[ix]];counts=np.bincount(y,minlength=3);present=np.flatnonzero(counts)
    pred=[]
    for f in families:
        x=xx if f=='fusion' else xx[:,:2] if f=='text' else xx[:,2:];p=np.zeros((len(tx),3))
        if len(present)==1:p[:,present[0]]=1.
        else:
            # Fixed total loss weight per subject compared to six answers; the L2 C remains .1.
            w=(len(ix)/(len(present)*counts[y]))*(6/len(qs));assert np.isclose(w.sum(),6*len(tr))
            clf=M.old.ex.classifier(.1,None).fit(x[ix],y,sample_weight=w)
            p[:,clf.classes_]=clf.predict_proba(x[tx])
        pred.append(p.reshape(len(te),len(qs),3))
    return np.array(pred)

def outer_task(task):
    tr,te=task
    return np.stack([pool(refit(tr,te,q,FAMILIES)) for q in SETS])

def inner_pair(te):
    te=np.array(te);tr=np.setdiff1d(np.arange(28),te);raw=[];trained=[];p=refit(tr,te,Q,('fusion',))[0]
    for q in SETS:
        raw.append(pool(p[:,q,:]));trained.append(pool(refit(tr,te,q,('fusion',))[0]) if q!=Q else raw[0]);
    return np.array([raw,trained],dtype=float)

def select_nested(pool_executor,ref_file):
    pairs=list(itertools.combinations(range(28),2));look={p:i for i,p in enumerate(pairs)}
    pp=np.stack(list(pool_executor.map(inner_pair,pairs,chunksize=5))); y=M.G['weighted'];choices=[]
    with np.load(ref_file) as z:
        te=z['test_people'].ravel();testp=z['probabilities'][:,:,:,-1];ids=z['person_ids']
    limits={'all':range(22),'five':range(1,7),'four':range(7,22)}
    for trial,held in enumerate(te):
        tr=np.setdiff1d(np.arange(28),held); vals=np.stack([pp[look[tuple(sorted((held,inner)))],:,:,int(inner>held)] for inner in tr],axis=-2)
        assert vals.shape==(2,22,27,3)
        for h,mode in enumerate(MODES):
            inner=vals[h].argmax(-1)
            for label,included in limits.items():
                # Decision is made only on training participants. Use Macro-F1, then more answers, then question order.
                sc={k:f1_score(y[tr],inner[k],labels=[0,1,2],average='macro',zero_division=0) for k in included}
                k=max(included,key=lambda k:(sc[k],len(SETS[k]),-k))
                pr=testp[trial,h,k,0];choices.append(dict(mode=mode,size_policy=label,participant=ids[held],removed=excluded(SETS[k]),
                    kept=shorten(SETS[k]),inner_macro_f1=sc[k],truth=int(y[held]),pred=int(pr.argmax()),p_low=pr[0],p_mid=pr[1],p_high=pr[2]))
    M.csv(HERE/'nested_lopo_choices.csv',choices)
    M.save_npz(HERE/'nested_inner_predictions.npz',pairs=pairs,probabilities=pp,question_sets=[shorten(q) for q in SETS],modes=MODES)

def sources():
    return [*M.sources(),PREV/'run.py',*(PREV/f'{s}_results.npz' for s in SCOPES),ROOT/'問題文.txt']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=8);ap.add_argument('--resume',action='store_true');args=ap.parse_args();begin=time.monotonic()
    src={str(p.relative_to(ROOT)):M.digest(p) for p in sources()};init()
    protocol=HERE/'protocol.json'
    if protocol.exists() and args.resume:assert json.loads(protocol.read_text())['source_sha256']==src
    else:M.write_json(protocol,dict(people=28,answers_per_person=6,folds=[28,1000,1000],schemes='fixed weighted_all28; all scoring labels unchanged',
        models={'text':'sentence/vocabulary difficulty','audio':'onset/mean continuous speech','fusion':'all four features'},
        retained_sets=[shorten(q) for q in SETS],modes={'fixed':'use stored six-answer fit, omit corresponding answer probabilities and re-normalize confidence weights',
            'refit':'fit on retained questions only and predict with those same questions; preprocessing from training respondents/retained rows only'},
        fixed='L2 LR C=.1; class balancing; same VAD and stable baseline relative difference; question median; RobustScaler; same answer pooling',
        shrinkage='multiply retained sample weights by 6/k to preserve six-answer total loss scale',
        nested='LOPO on outer27 for each scenario, choose highest macroF1; ties more answers then canonical order; 6 allowed or fixed-size assessment',
        paired_question_effect='all 6->5 and 5->4 pairs; matched retained question counts; no generalization/causal inference from selected maxima',source_sha256=src))
    checks=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=init) as ex:
        for scope in SCOPES:
            with np.load(PREV/f'{scope}_results.npz') as z:
                old=z['ref'];raw=z['answer'];y=z['truth'][:,0];tr=z['train_people'];te=z['test_people'];ids=z['person_ids']
            checks.append(dict(scope=scope,n_folds=len(te),people_disjoint=all(not np.intersect1d(a,b).size for a,b in zip(tr,te))))
            fixed=np.stack([pool(raw[:,:,:,q,:]) for q in SETS],axis=1);path=HERE/f'{scope}_predictions.npz';reuse=path.exists() and args.resume
            if reuse:
                with np.load(path) as zz:
                    p=zz['probabilities'];np.testing.assert_array_equal(p[:,0],fixed)
                    np.testing.assert_array_equal(zz['truth'],y);np.testing.assert_array_equal(zz['test_people'],te)
                trained=p[:,1]
            else:
                by_fold=[]
                for i,out in enumerate(ex.map(outer_task,zip(tr,te),chunksize=7),start=1):
                    by_fold.append(out)
                    if i%250==0 or i==len(te):print(scope,i,'/',len(te),round(time.monotonic()-begin,1),'s',flush=True)
                trained=np.stack(by_fold);p=np.stack([fixed,trained],axis=1)
            assert p.shape==(len(te),2,22,3,len(te[0]),3) and np.isfinite(p).all() and np.allclose(p.sum(-1),1)
            np.testing.assert_allclose(fixed[:,0],old,atol=1e-12);np.testing.assert_allclose(trained[:,0],old,atol=1e-10)
            np.testing.assert_array_equal(p[:,:,0].argmax(-1),np.broadcast_to(old[:,None].argmax(-1),p[:,:,0].shape[:-1]))
            checks[-1]['max_diff_vs_previous']=float(np.max(np.abs(p[:,:,0]-old[:,None])))
            if not reuse:M.save_npz(path,probabilities=p,truth=y,train_people=tr,test_people=te,person_ids=ids,
                       question_sets=[shorten(q) for q in SETS],modes=MODES,families=FAMILIES)
        print('Training-only subset selection start',flush=True)
        select_nested(ex,HERE/'train27_test1_predictions.npz')
    assert all(M.digest(ROOT/k)==v for k,v in src.items())
    M.write_json(HERE/'verification.json',dict(checks=checks,all_previous_operating_conditions_reproduced=True,source_unchanged=True,elapsed_seconds=time.monotonic()-begin))
    print('DONE',round(time.monotonic()-begin,1),flush=True)

if __name__=='__main__':main()
