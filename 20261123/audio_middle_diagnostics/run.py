from pathlib import Path
import argparse, functools, hashlib, importlib.util, itertools, json, math, os, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; SOURCE=HERE.parent/'audio_subset_holdout'
sys.dont_write_bytecode=True
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[var]='1'
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
s=importlib.util.spec_from_file_location('previous_subset_runner',SOURCE/'run.py'); old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
SCOPES=('train27_test1','train25_test3','train22_test6')
FORMS=('rel','raw','diff'); CONFIGS=tuple(itertools.product(FORMS,repeat=2)); NAMES=tuple('/'.join(q) for q in CONFIGS)
COLS=('sentence','vocabulary','onset','run'); GROUPS={'sentence':(0,), 'vocabulary':(1,), 'onset':(2,), 'run':(3,), 'text':(0,1),'audio':(2,3)}
G={}

def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write_json(where,value):
    with where.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2)
def save_npz(where,**data):
    with where.open('xb') as f:np.savez_compressed(f,**data)
def csv(where,rows):
    with where.open('x',encoding='utf-8-sig',newline='') as f:pd.DataFrame(rows).to_csv(f,index=False)

def init():
    old.init();d=old.G['d']; ix=np.stack(list(d.person_rows.values()));assert ix.shape==(28,6)
    # Legacy input row order is maintained for training; each evaluation person gets q1..q6.
    G.update(d=d,x=d.v[d.g['aidx'],:2],b=d.v[d.g['nidx'],:2],t=d.g['text'],q=np.array(d.g['q']),
             rows=ix,weighted=old.G['weighted'],original=d.coarse,items=old.G['X'])
    G['q_indices']=[np.flatnonzero(G['q']==q) for q in sorted(set(G['q']))]
    assert np.isfinite(np.c_[G['t'],G['x'],G['b']]).all()
    G['diff']=G['x']-G['b']; G['absb']=np.abs(G['b'])

def scaled(x,ix):
    # Inputs are finite; median imputation is therefore the identity.
    quant=np.nanpercentile(x[ix],[25,50,75],axis=0);scale=quant[2]-quant[0]
    scale[scale<10*np.finfo(scale.dtype).eps]=1.
    return (x-quant[1])/scale,quant[1],scale

def transforms(ix):
    floor=np.maximum(.1*np.median(G['absb'][ix],axis=0),.001)
    raw=np.array([G['diff']/(G['absb']+floor),G['x'],G['diff']]);centered=raw.copy()
    for q in G['q_indices']:
        train_q=q[np.isin(q,ix,assume_unique=True)];assert len(train_q)>0
        centered[:,q,:]-=np.median(raw[:,train_q,:],axis=1)[:,None,:]
    text,tc,ts=scaled(G['t'],ix)
    aud=[];centers=[];scales=[]
    for a in centered:
        z,c,s=scaled(a,ix);aud.append(z);centers.append(c);scales.append(s)
    return text,np.array(aud),floor,raw,centered,np.array(centers),np.array(scales)

def label_sets(tr):
    counts=G['items'][tr].sum(axis=0)
    points=1./((counts+1)/(len(tr)+2));points*=100/points.sum()
    strict=np.searchsorted([36.,56.],G['items']@points,side='right')
    return [G['weighted'],G['original'],strict]

def fit(xx,ix,tx,y,details=False):
    yf=y[G['d'].who[ix]];cc=np.bincount(yf,minlength=3);present=np.flatnonzero(cc);p=np.zeros((len(tx),3));coef=np.zeros((3,xx.shape[1]));inter=np.zeros(3)
    if len(present)==1:
        p[:,present]=1.;return p.reshape(-1,6,3),coef,inter,present
    sw=len(ix)/(len(present)*cc[yf]);m=old.ex.classifier(.1,None).fit(xx[ix],yf,sample_weight=sw)
    p[:,m.classes_]=m.predict_proba(xx[tx]);
    if details:
        if len(present)==2:
            # sklearn uses sigmoid of decision score in its binary LR.
            coef[present]=np.stack([-m.coef_[0]/2,m.coef_[0]/2]);inter[present]=np.array([-m.intercept_[0]/2,m.intercept_[0]/2])
        else:coef[present]=m.coef_;inter[present]=m.intercept_
        np.testing.assert_allclose(softmax(xx[tx]@coef[present].T+inter[present],axis=-1),p[:,present],atol=1e-12)
    return p.reshape(-1,6,3),coef,inter,present

def weight(p):
    ordered=np.sort(p,axis=-1);w=np.maximum(.05,ordered[...,-1]-ordered[...,-2]);return w/w.sum(axis=-1,keepdims=True)
def pool(p,w):return np.einsum('...qc,...q->...c',p,w)
def variants(p):return np.stack([pool(p,weight(p)),p.mean(-2)])
def feat(text,aud,config):
    a,b=map(FORMS.index,config);return np.column_stack([text,aud[a,:,0],aud[b,:,1]])
def split(tr,te):
    tr=np.asarray(tr);te=np.asarray(te);ix=np.sort(G['rows'][tr].ravel());tx=G['rows'][te].ravel();return tr,te,ix,tx
def absent(present,log):
    z=np.zeros((*log.shape[:-1],3));z[...,present]=softmax(log[...,present],axis=-1);return z

def main_fold(task):
    scope,trial,tr,te=task;tr,te,ix,tx=split(tr,te);text,aud,floor,raw,centered,centers,scales=transforms(ix);yy=label_sets(tr);y=yy[0]
    x=feat(text,aud,CONFIGS[0]);p,coef,bias,classes=fit(x,ix,tx,y,True);w=weight(p)
    t,*_=fit(text,ix,tx,y);a,*_=fit(x[:,2:],ix,tx,y)
    xx=x[tx].reshape(-1,6,4);contribution=xx[:,:,None,:]*coef[None,None,:,:];scores=contribution.sum(-1)+bias
    np.testing.assert_allclose(absent(classes,scores),p,atol=1e-12)
    cf=[]
    for group,indices in GROUPS.items():
        neutral=absent(classes,scores-contribution[...,indices].sum(-1))
        cf.append(np.stack([pool(neutral,w),pool(neutral,weight(neutral))]))
    # All four score-difference terms for each contrast, plus intercept. Undefined if a class was absent.
    vals=np.concatenate([contribution,np.broadcast_to(bias[None,None,:,None],(*p.shape,1))],axis=-1)
    deltas=np.stack([vals[:,:,1]-vals[:,:,0],vals[:,:,1]-vals[:,:,2]],axis=2)
    for j,c in enumerate([0,2]):
        if c not in classes or 1 not in classes:deltas[:,:,j]=np.nan
    outs=[]
    for k,labels in enumerate(yy):
        out=[]
        for j,c in enumerate(CONFIGS):
            pr=p if k==0 and j==0 else fit(feat(text,aud,c),ix,tx,labels)[0]
            out.append(variants(pr))
        outs.append(out)
    return dict(truth=np.array([v[te] for v in yy]),pred_all=np.array(outs),ref=np.stack([pool(z,weight(z)) for z in [t,a,p]]),
        answer=np.stack([t,a,p]),weights=np.stack([weight(z) for z in [t,a,p]]),deltas=deltas,neutral=np.array(cf),
        raw=raw[:,tx].reshape(3,-1,6,2),centered=centered[:,tx].reshape(3,-1,6,2),standard=aud[:,tx].reshape(3,-1,6,2),
        baseline=G['b'][tx].reshape(-1,6,2),answer_values=G['x'][tx].reshape(-1,6,2),floor=floor,relative_scale=scales[0],
        coefficients=coef,bias=bias,train_support=np.array([np.bincount(l[tr],minlength=3) for l in yy]),
        input_scaled=xx,relative_center=centers[0])

def finite_chunk(task):
    te_chunk,=task
    rows=np.empty((len(te_chunk),3,len(CONFIGS),2,te_chunk.shape[1]),dtype=np.uint8)
    truth=np.empty((len(te_chunk),3,te_chunk.shape[1]),dtype=np.uint8)
    for i,te in enumerate(te_chunk):
        tr,te,ix,tx=split([j for j in range(28) if j not in te],te)
        text,aud,*_=transforms(ix);matrices=[feat(text,aud,c) for c in CONFIGS]
        cache={}
        for k,y in enumerate(label_sets(tr)):
            truth[i,k]=y[te];key=tuple(y[tr])
            if key not in cache:cache[key]=np.array([variants(fit(x,ix,tx,y)[0]).argmax(-1) for x in matrices])
            rows[i,k]=cache[key]
    return rows,truth

def sources():
    return [*(SOURCE/f'{scope}_predictions.npz' for scope in SCOPES),SOURCE/'run.py',SOURCE/'participant_labels.csv',
            ROOT/'20261112/item_difficulty_weighting/再採点_全28名.csv',ROOT/'20261028/extended_vad_search/energy_cache.npz',
            ROOT/'20261028/extended_vad_search/recording_map.csv',ROOT/'20261028/extended_vad_search/input_snapshot.csv']

def run_primary(pool):
    init();d=G['d'];original=d.g['text'].copy();out=[]
    # Parity of 3 raw input transforms on a subset; held-out feature changes may not affect train transforms.
    sample=np.arange(22);ix=d.rows(sample);te=d.rows(np.arange(22,28));text,aud,*_=transforms(ix)
    np.testing.assert_allclose(feat(text,aud,CONFIGS[0]),d.matrix(tuple(sample),'fusion')[:,:4],atol=1e-12)
    original_x=G['x'].copy();original_b=G['b'].copy();original_abs=G['absb'].copy();original_diff=G['diff'].copy()
    try:
        G['t'][te]=5000;G['x'][te]=4000;G['b'][te]=1500;G['absb'][te]=1500;G['diff'][te]=2500
        t2,a2,*_=transforms(ix);np.testing.assert_allclose(text[ix],t2[ix]);np.testing.assert_allclose(aud[:,ix],a2[:,ix])
    finally:G.update(t=original,x=original_x,b=original_b,absb=original_abs,diff=original_diff);d.g['text'][:]=original;d.matrices.clear()
    for scope in SCOPES:
        ref=np.load(SOURCE/f'{scope}_predictions.npz');te=ref['test_people'];tr=ref['train_people']
        selected=list(pool.map(main_fold,[(scope,j,tt,ee) for j,(tt,ee) in enumerate(zip(tr,te))],chunksize=10))
        z={k:np.array([r[k] for r in selected]) for k in selected[0]};p=ref['probabilities'];ids=list(ref['models'])
        np.testing.assert_array_equal(z['truth'],ref['truth'])
        err=float(np.max(np.abs(z['ref']-p[:,0,[ids.index(m) for m in ['text','audio_01','fusion_01']]])))
        assert err<1e-10,err
        np.testing.assert_allclose(z['pred_all'][:,:,0,0],p[:,:,ids.index('fusion_01')],atol=1e-10)
        np.testing.assert_array_equal(z['pred_all'][:,:,0,0].argmax(-1),p[:,:,ids.index('fusion_01')].argmax(-1))
        save_npz(HERE/f'{scope}_results.npz',**z,train_people=tr,test_people=te,person_ids=np.array(d.ids),configs=NAMES,schemes=old.SCHEMES,groups=tuple(GROUPS))
        out.append(dict(scope=scope,folds=len(te),max_abs_probability_error=err));print('PRIMARY',out[-1],flush=True)
    write_json(HERE/'primary_checks.json',dict(scores_verified=True,all_folds_probability_reproduced=out,held_out_feature_mutation_passed=True))

def run_finite(pool, sizes):
    init();started=time.monotonic()
    for n in sizes:
        te=np.array(list(itertools.combinations(range(28),n)),dtype=np.uint8); assert len(te)==math.comb(28,n)
        base=HERE/f'exhaustive_test{n}';base.mkdir(exist_ok=True)
        chunks=[te[j:j+128] for j in range(0,len(te),128)]; now=[]
        for j,ch in enumerate(chunks):
            path=base/f'{j:04d}.npz'
            if path.exists():
                with np.load(path) as loaded:np.testing.assert_array_equal(loaded['test_people'],ch)
            else:now.append((j,ch))
        # Keep bounded submission so progress reports track the actual checkpointed work.
        for start in range(0,len(now),40):
            batch=now[start:start+40]
            for (j,ch),(pred,y) in zip(batch,pool.map(finite_chunk,[(ch,) for j,ch in batch])):
                save_npz(base/f'{j:04d}.npz',test_people=ch,pred=pred,truth=y)
            print('EXHAUSTIVE',n,start+len(batch),'/',len(now),'chunks this launch; seconds',round(time.monotonic()-started,1),flush=True)
        print('EXHAUSTIVE COMPLETE',n,len(te),'splits',flush=True)

def main():
    arg=argparse.ArgumentParser();arg.add_argument('mode',choices=['primary','exhaustive']);arg.add_argument('--workers',type=int,default=4);arg.add_argument('--sizes',nargs='+',type=int,default=[1,3,6]);args=arg.parse_args()
    src={str(p.relative_to(ROOT)):digest(p) for p in sources()};start=time.monotonic(); warnings.simplefilter('error',ConvergenceWarning)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=init) as pool:
        if args.mode=='primary':run_primary(pool)
        else:run_finite(pool,args.sizes)
    assert all(digest(ROOT/p)==h for p,h in src.items())
    path=HERE/f'run_{args.mode}_{time.time_ns()}.json'
    write_json(path,dict(mode=args.mode,wall_seconds=time.monotonic()-start,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(time.time()-(time.monotonic()-start))),
                          finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),sources_unchanged=src,sizes=args.sizes,workers=args.workers))

if __name__=='__main__':main()
