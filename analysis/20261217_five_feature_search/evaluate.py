"""Fixed 32-person evaluation of all 31 nonempty subsets of T/L/R/M/P."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
import importlib.util
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.exceptions import ConvergenceWarning

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'20261215_core3_validity'))
from main import c, N, AA, NN, IDS, Y, Q, LABEL, PROB, LOPO_TR, TRUTH, trainmask, correction
from main import fit_fold, transform, stats

SRC_PATH = ROOT/'compare_reslut/analysis_output/transfer_perovskite/run.py'
spec = importlib.util.spec_from_file_location('recording_input',SRC_PATH)
source = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = source
spec.loader.exec_module(source)
FEATURES = 'TLRMP'
NAMES = dict(T='発声待ち時間',L='平均連続発話時間',R='内部発話割合',
             M='回答途中のポーズ長の中央値',P='0.5秒以上のポーズが全ポーズ回数に占める割合')
SUBS = {''.join(FEATURES[i] for i in ix):ix for n in range(1,6) for ix in combinations(range(5),n)}
BASEKEY='TLR'
FULLKEY='TLRMP'
MODES=('audio','fusion80')
indices=np.arange(N)
EXTRACTED=None


def write(out,name,rows):
    pd.DataFrame(rows).to_csv(out/name,mode='x',encoding='utf-8-sig',index=False)


def get_audio(out,workers):
    d,ids,paper,labels=source.load_d()
    np.testing.assert_array_equal(ids,IDS)
    np.testing.assert_array_equal(labels,Y)
    audio,normal,audit=source.extract(d,['pause_median','long_pause_fraction'],out,workers)
    np.testing.assert_allclose(audio[:,:3],AA,atol=1e-10,rtol=0)
    np.testing.assert_allclose(normal[:,:3],NN,atol=1e-10,rtol=0)
    assert audio.shape==normal.shape==(192,5)
    assert np.isfinite(audio).all() and np.isfinite(normal).all()
    assert ((0<=audio[:,4])&(audio[:,4]<=1)).all() and ((0<=normal[:,4])&(normal[:,4]<=1)).all()
    return (audio,normal),audit


def one_fold(task):
    global EXTRACTED
    tr,test=task
    a,n=EXTRACTED
    mask=trainmask(tr)
    x=transform(correction(tr,a,n),mask)[0]
    assert not np.isin(tr,test).any()
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        p=np.stack([fit_fold(x,mask,test,ix,TRUTH) for ix in SUBS.values()])
    return test,p


def with_text(p,ids,mode):
    return p if mode=='audio' else .8*p+.2*Q[np.asarray(ids)]


def baseline_replay(p):
    z=pd.read_csv(HERE.parent/'20261216_fusion_robustness/tables/baseline_predictions.csv').set_index(['mode','participant_id'])
    pp=p[list(SUBS).index(BASEKEY)]
    errors={}
    for m,v in [('text',Q)]+[(mode,with_text(pp,indices,mode)) for mode in MODES]:
        prev=z.loc[m].loc[IDS]
        met,_,cls=stats(v,Y,m)
        assert np.array_equal(prev.pred,cls) and np.array_equal(prev.truth,LABEL[Y])
        assert met['correct']=={'text':14,'audio':25,'fusion80':25}[m]
        errors[m]=float(abs(prev[PROB].to_numpy()-v).max())
        assert errors[m]<1e-10
    print('Saved baselines reproduced',errors,flush=True)
    # Cross-check all seven already-known nonempty combinations of T/L/R too.
    established=pd.read_csv(HERE.parent/'20261215_core3_validity/results/metrics.csv').query("route=='lopo32'").set_index(['mode','features'])
    for m in MODES:
        for i,k in enumerate(SUBS):
            if set(k)-set(BASEKEY):
                continue
            met,_,_=stats(with_text(p[i],indices,m),Y,m)
            assert met['correct']==established.loc[(m,k),'correct']
            assert abs(met['macro_f1']-established.loc[(m,k),'macro_f1'])<1e-10
    return errors


def summary(out,outer,inner):
    metrics=[]; score=[]; cm=[]; innerrows=[]; picked=[]; comparisons=[]
    probs={}
    def pack(mode,key,p,route):
        m,cx,pred=stats(p,Y,mode)
        feat='先行テキストのみ' if mode=='text' else '内側LOPOで選択' if key=='nested' else '＋'.join(NAMES[f] for f in key)
        tag=dict(route=route,mode=mode,key=key,features=feat)
        metrics.append(dict(**tag,**m))
        score.extend(dict(**tag,id=pid,truth=LABEL[Y[i]],predicted=LABEL[pred[i]],**dict(zip(PROB,p[i])))
                     for i,pid in enumerate(IDS))
        cm.extend(dict(**tag,truth=LABEL[i],predicted=LABEL[j],count=cx[i,j]) for i,j in np.ndindex(3,3))
        probs[mode,key]=pred
    pack('text','text',Q,'fixed')
    summary_rows=[]
    keys=list(SUBS)
    for mode in MODES:
        p=with_text(outer,indices,mode)
        for k,z in zip(keys,p):
            pack(mode,k,z,'fixed')
        nested=np.empty_like(Q)
        for i,tr in enumerate(LOPO_TR):
            z=with_text(inner[i][:,tr,:],tr,mode)
            results=[stats(a,Y[tr],mode)[0] for a in z]
            order=[(m['correct'],m['macro_f1'],-len(k),-j) for j,(m,k) in enumerate(zip(results,keys))]
            j=max(range(len(keys)),key=lambda k:order[k])
            nested[i]=p[j,i]
            picked.append(dict(mode=mode,held_out=IDS[i],features=keys[j],
                               correct=stats(nested[i:i+1],Y[i:i+1],mode)[0]['correct'],
                               inner_correct=results[j]['correct'],inner_macro_f1=results[j]['macro_f1']))
            innerrows.extend(dict(mode=mode,held_out=IDS[i],features=k,correct=m['correct'],
                                  macro_f1=m['macro_f1'],selected=h==j) for h,(k,m) in enumerate(zip(keys,results)))
        pack(mode,'nested',nested,'nested')
        frame=pd.DataFrame([m for m in metrics if m['mode']==mode and m['route']=='fixed'])
        frame['n_features']=frame.key.str.len()
        frame['order']=frame.key.map({k:j for j,k in enumerate(keys)})
        ranked=frame.sort_values(['correct','macro_f1','n_features','order'],ascending=[False,False,True,True])
        ranked.insert(0,'rank',np.arange(1,len(ranked)+1))
        write(out,mode+'_探索順.csv',ranked.drop(columns='order'))
        best=ranked.key.iloc[0]
        ref=probs[mode,BASEKEY]==Y
        for key,method in [(FULLKEY,'fixed5'),('nested','nested'),(best,'exploratory_best')]:
            m=next(x for x in metrics if x['key']==key and x['mode']==mode)
            summary_rows.append(dict(selection=method,**m))
            pred=probs[mode,key]==Y
            a,b=int((pred&~ref).sum()),int((ref&~pred).sum())
            comparisons.append(dict(mode=mode,selection=method,key=key,better=a,worse=b,n=len(Y),
                                    p_exact_mcnemar=binomtest(a,a+b).pvalue if a+b and method!='exploratory_best' else np.nan))
        summary_rows.append(dict(selection='fixed3',**next(x for x in metrics if x['key']==BASEKEY and x['mode']==mode)))
        print(mode,ranked[['key','correct','low_correct','mid_correct','high_correct','macro_f1']].head(8).to_string(index=False),flush=True)
    write(out,'全組合せ成績.csv',metrics)
    write(out,'混同行列.csv',cm)
    write(out,'被験者別予測.csv',score)
    write(out,'入れ子で選んだ特徴.csv',picked)
    write(out,'内側LOPOの全成績.csv',innerrows)
    write(out,'基準との正誤比較.csv',comparisons)
    summary_rows.insert(0,dict(selection='text',**metrics[0]))
    df=pd.DataFrame(summary_rows)
    write(out,'結果節に使う成績.csv',df)
    print(df[['mode','key','selection','correct','low_correct','mid_correct','high_correct','macro_f1']].round(4).to_string(index=False),flush=True)


def run(out,workers):
    global EXTRACTED
    assert not out.exists() and out.resolve().parent==HERE
    out.mkdir(mode=0o700)
    EXTRACTED,audit=get_audio(out,workers)
    outer=np.empty((len(SUBS),N,3))
    inner=np.full((N,len(SUBS),N,3),np.nan)
    with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as pool:
        for i,z in pool.map(one_fold,[(tr,[i]) for i,tr in enumerate(LOPO_TR)],chunksize=3):
            outer[:,i[0],:]=z[:,0,:]
        audit['max_abs_error_by_mode']=baseline_replay(outer)
        (out/'音声と基準の照合.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
        pairs=[(indices[(indices!=i)&(indices!=j)],[i,j]) for i,j in combinations(range(N),2)]
        for k,([i,j],z) in enumerate(pool.map(one_fold,pairs,chunksize=4),1):
            inner[i,:,j,:]=z[:,1,:]
            inner[j,:,i,:]=z[:,0,:]
            if k%100==0:
                print('Nested 30-person training splits',k,'/',len(pairs),flush=True)
    assert all(np.isfinite(inner[i][:,tr,:]).all() for i,tr in enumerate(LOPO_TR))
    summary(out,outer,inner)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=HERE/'results')
    ap.add_argument('--workers',type=int,default=6)
    opt=ap.parse_args()
    run(opt.out,opt.workers)
