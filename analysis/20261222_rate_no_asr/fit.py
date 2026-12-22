from shared import *
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from sklearn.model_selection import StratifiedKFold
K='TLRPGD'
X='NVEnveSW'
if __name__=='__main__':
    d=m.get('seven')
    a=get('detected')
    ids=['id','condition','q']
    d=d.merge(a[ids+list('NVEnve')],on=ids,validate='one_to_one')
    d['G']=d.whole_ratio
    d['D']=(d.speech_span_seconds-d.active_seconds).round(2)
    assert len(d)==420
    save('features',d[ids+['selected']+list(K+X)])
    print('missing',d.groupby('condition')[list(X)].agg(lambda x:x.isna().sum()),flush=True)
    old=m.subsets(K)
    keys=old+[j+v for j in ['']+old for v in 'NVES']+[j+v for j in ['','TL','TLR',K] for v in ['NVE','n','v','e','W','Nn','Vv','Ee','SW']]
    cols=K+X
    m.FORM='relative'
    m.A,m.N=m.pairmat(d,cols)
    m.IX=[tuple(cols.index(i) for i in key) for key in keys]
    tr0=[(tr,[i]) for i,tr in enumerate(m.LOPO_TR)]
    splits=[list(StratifiedKFold(5,shuffle=True,random_state=s).split(m.PS,m.Y)) for s in range(20261221,20261231)]
    p=np.full((len(keys),32,3),np.nan)
    rep=np.full((10,*p.shape),np.nan)
    with ProcessPoolExecutor(8,mp_context=get_context('fork')) as pool:
        for group,z in pool.map(m.fit,tr0):p[:,group]=z
        for j,(group,z) in enumerate(pool.map(m.fit,[v for w in splits for v in w])):rep[j//5,:,group,:]=z.transpose(1,0,2)
    assert np.isfinite(p).all() and np.isfinite(rep).all()
    with (H/'cache/out.npz').open('xb') as f:np.savez_compressed(f,p=p,rep=rep,keys=keys)
    print("done",len(keys))
