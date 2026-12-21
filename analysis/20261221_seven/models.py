from base import *
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from sklearn.model_selection import StratifiedKFold
from sklearn.exceptions import ConvergenceWarning
import warnings
PS=np.arange(32)
modes=['audio','fusion80']
def corr(a,n,tr,center=True,form='relative'):
    mask=trainmask(tr)
    eps=np.maximum(.001,.1*np.nanmedian(abs(n[mask]),axis=0))
    z=(a-n)/(abs(n)+eps) if form=='relative' else a.copy()
    if center:
        for q in range(6):
            use=c.LEGACY&(c.QA==q)
            z[use]-=np.nanmedian(z[use&mask],axis=0)
    return z
def fit(args):
    tr,te=args
    mask=trainmask(tr)
    assert not set(tr)&set(te)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        xx=transform(corr(A,N,tr,form=FORM),mask)[0]
        return te,np.stack([fit_fold(xx,mask,te,j) for j in IX])
def apply(p,mode,q=Q):
    return p if mode=='audio' else .8*p+.2*q
def codes(p,mode):
    return p.argmax(-1) if mode=='audio' else c.pick(p)
def metric(y,p):
    z=np.eye(3)[p]
    real=np.eye(3)[y]
    num=(z*real).sum(-2)
    den=(z+real).sum(-2)
    return num.sum(-1).astype(int),np.divide(num*2,den,out=np.zeros_like(den),where=den>0).mean(-1)
def setup(data,cols,form='relative'):
    global A,N,IX,KEYS,FORM
    FORM=form
    A,N=pairmat(data,cols)
    KEYS=subsets(cols)
    IX=[tuple(cols.index(k) for k in ss) for ss in KEYS]
def replay(pa):
    df=pd.read_csv(R/'analysis/20261215_core3_validity/results/predictions.csv').query('route=="lopo32"')
    out=[]
    for mode in ['text',*modes]:
        for key in (['text'] if mode=='text' else subsets('TLR')):
            p=Q if mode=='text' else apply(pa[KEYS.index(key)],mode)
            prev=df[(df['mode']==mode)&(df.features==key)].set_index('id').loc[IDS]
            err=abs(prev[PROB].to_numpy()-p).max()
            assert err<1e-10 and np.array_equal(prev.predicted,c.LABEL[codes(p,mode)])
            out.append(dict(mode=mode,key=key,max_err=err,correct=(codes(p,mode)==Y).sum()))
    return out
def run(data,cols,prefix,workers=4,nest=False,form='relative'):
    setup(data,cols,form)
    p=np.full((len(KEYS),32,3),np.nan)
    tr0=[(tr,[i]) for i,tr in enumerate(LOPO_TR)]
    with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as pool:
        for group,z in pool.map(fit,tr0):p[:,group]=z
        assert np.isfinite(p).all()
        if form=='relative':save(prefix+'_replay',replay(p))
        splits=[list(StratifiedKFold(5,shuffle=True,random_state=s).split(PS,Y)) for s in range(20261221,20261231)]
        rep=np.full((10,*p.shape),np.nan)
        for j,(group,z) in enumerate(pool.map(fit,[v for w in splits for v in w])):rep[j//5,:,group,:]=z.transpose(1,0,2)
        assert np.isfinite(rep).all()
        print('fixed complete',prefix,flush=True)
        if nest:
            inner=np.full((32,len(KEYS),32,3),np.nan)
            tasks=[(PS[(PS!=i)&(PS!=j)],[i,j]) for i,j in combinations(PS,2)]
            for k,([i,j],z) in enumerate(pool.map(fit,tasks)):
                inner[i,:,j]=z[:,1];inner[j,:,i]=z[:,0]
                if k%100==99:print('inner pairs',k+1,flush=True)
        else:inner=np.empty(0)
    with (H/'cache'/(prefix+'.npz')).open('xb') as f:np.savez_compressed(f,p=p,rep=rep,inner=inner,keys=KEYS)

if __name__=='__main__':
    if sys.argv[1]=='gate':
        setup(raw(get('vad')),'TLR')
        pa=np.stack([fit((tr,[i]))[1][:,0] for i,tr in enumerate(LOPO_TR)],axis=1)
        df=replay(pa)
        save('gate',df)
        print(df)
    elif sys.argv[1]=='main':run(get('seven'),K,'main',workers=9,nest=True)
    elif sys.argv[1]=='raw':run(get('seven'),K,'raw',workers=8,form='raw')
    elif sys.argv[1]=='timing':run(raw(get('vad')),'TLRPF','timing32',workers=3)
