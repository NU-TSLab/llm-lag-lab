"""Secondary: see whether the paired correction effect depends on fixed VAD choice."""
from pathlib import Path
import argparse,importlib.util,os,sys,time,warnings
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
S=importlib.util.spec_from_file_location('middle_run',HERE/'run.py');M=importlib.util.module_from_spec(S);S.loader.exec_module(M)
import numpy as np
from sklearn.exceptions import ConvergenceWarning

CONFIGS=dict(gap035={**M.old.ex.a.WIN,'gap_seconds':.35},legacy=M.old.ex.a.BASE)

def init(name):
    M.init();warnings.simplefilter('error',ConvergenceWarning)
    a=M.old.ex.a;v,_=a.r.features(CONFIGS[name]);assert v is not None
    d=M.G['d'];x=v[d.g['aidx'],:2];b=v[d.g['nidx'],:2];M.G.update(x=x,b=b,diff=x-b,absb=np.abs(b))

def run_fold(case):
    tr,te,ix,tx=M.split(*case);text,aud,*_=M.transforms(ix);y=M.G['weighted'];
    return np.array([M.variants(M.fit(M.feat(text,aud,c),ix,tx,y)[0]).argmax(-1) for c in M.CONFIGS])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=3);args=ap.parse_args();start=time.monotonic()
    src={p:M.digest(p) for p in M.sources()}
    for name in CONFIGS:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=init,initargs=(name,)) as pool:
            for scope in M.SCOPES:
                with np.load(M.SOURCE/f'{scope}_predictions.npz') as z:
                    te=z['test_people'];tr=z['train_people'];y=z['truth'][:,0];ids=z['person_ids']
                pp=np.array(list(pool.map(run_fold,zip(tr,te),chunksize=10)))
                M.save_npz(HERE/f'vad_{name}_{scope}.npz',pred=pp,truth=y,test_people=te,person_ids=ids,configs=M.NAMES)
                print(name,scope,len(te),round(time.monotonic()-start,1),flush=True)
    assert all(M.digest(p)==h for p,h in src.items())
    M.write_json(HERE/'vad_sensitivity_validation.json',dict(settings=CONFIGS,source_unchanged=True,wall_seconds=time.monotonic()-start))
if __name__=='__main__':main()
