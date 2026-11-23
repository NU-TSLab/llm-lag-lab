"""After the primary split enumeration, check the VAD dependence over exactly those splits."""
from pathlib import Path
import argparse,itertools,math,sys,time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import vad_sensitivity as v
import summarize as s
m=v.M;HERE=Path(__file__).resolve().parent
FORMS=(('rel','rel'),('raw','raw'),('diff','diff'))
# A one-factor threshold check is distinct from the previous multi-parameter VAD comparison.
SETTINGS=(*v.CONFIGS,'shift0')
def initialize(name):
    if name=='shift0':v.CONFIGS[name]={**m.old.ex.a.WIN,'shift_db':0.}
    v.init(name)

def evaluate(te):
    rows=np.empty((len(te),len(FORMS),2,te.shape[-1]),dtype=np.uint8)
    for j,ee in enumerate(te):
        tr,ee,ix,tx=m.split([i for i in range(28) if i not in ee],ee)
        text,aud,*_=m.transforms(ix);y=m.G['weighted']
        for i,c in enumerate(FORMS):
            rows[j,i]=m.variants(m.fit(m.feat(text,aud,c),ix,tx,y)[0]).argmax(-1)
    return rows

def summarize(folder,name):
    cases=[];pred=[];truth=[]
    for f in sorted(folder.glob('*.npz')):
        with np.load(f) as a:cases.append(a['test_people']);pred.append(a['pred']);truth.append(a['truth'])
    te=np.concatenate(cases);p=np.concatenate(pred);y=np.concatenate(truth)
    assert len(te)==math.comb(28,6)
    ref=np.load(m.SOURCE/'train22_test6_predictions.npz');lookup={tuple(z):i for i,z in enumerate(te)}
    ee=ref['test_people'];idx=[lookup[tuple(sorted(z))] for z in ee];order=np.argsort(ee,axis=1)
    if name!='shift0':
        ro=np.load(HERE/f'vad_{name}_train22_test6.npz')
        np.testing.assert_array_equal(p[idx],np.take_along_axis(ro['pred'][:,[0,4,8]],order[:,None,None,:],axis=-1))
        np.testing.assert_array_equal(y[idx],np.take_along_axis(ro['truth'],order,axis=-1))
    else:
        initialize(name);np.testing.assert_array_equal(p[idx[:15]],evaluate(te[idx[:15]]))
        np.testing.assert_array_equal(y[idx],np.take_along_axis(ref['truth'][:,0],order,axis=-1))
    result=[dict(vad=name,folds=len(te),config='/'.join(c),aggregation=agg,**s.metric(y,p[:,j,k],p[:,0,0],te))
            for j,c in enumerate(FORMS) for k,agg in enumerate(s.CONDITIONS)]
    m.csv(HERE/f'exact_vad_{name}.csv',result)

def main():
    a=argparse.ArgumentParser();a.add_argument('--workers',type=int,default=4);args=a.parse_args()
    paths=sorted((HERE/'exhaustive_test6').glob('*.npz'));assert len(paths)==math.ceil(math.comb(28,6)/128), 'Run main full split enumeration first'
    start=time.monotonic();expected={p:m.digest(p) for p in m.sources()}
    for name in SETTINGS:
        folder=HERE/f'exhaustive_vad_{name}';folder.mkdir(exist_ok=True);n=0
        if (HERE/f'exact_vad_{name}.csv').exists():continue
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(name,)) as pool:
            for start_idx in range(0,len(paths),48):
                inputs=[]
                for src in paths[start_idx:start_idx+48]:
                    with np.load(src) as zz:te=zz['test_people'];y=zz['truth'][:,0]
                    if (folder/src.name).exists():
                        with np.load(folder/src.name) as a_:np.testing.assert_array_equal(a_['test_people'],te)
                    else:inputs.append((src,te,y))
                for (src,te,y),p in zip(inputs,pool.map(evaluate,[z[1] for z in inputs])):
                    m.save_npz(folder/src.name,test_people=te,pred=p,truth=y);n+=len(te)
                print('VAD-SPLIT',name,min(start_idx+48,len(paths)),'/',len(paths),'elapsed',round(time.monotonic()-start,1),flush=True)
        summarize(folder,name)
    assert all(m.digest(p)==h for p,h in expected.items());m.write_json(HERE/f'exhaustive_vad_log_{time.time_ns()}.json',dict(seconds=time.monotonic()-start,sources_unchanged=True))

if __name__=='__main__':main()
