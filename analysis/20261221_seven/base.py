from audio import *
from scipy.stats import rankdata, spearmanr,binomtest
from itertools import combinations,product
sys.path.insert(0,str(R/'analysis/20261215_core3_validity'))
from main import c, Q, Y, IDS, LOPO_TR, PROB, stats, fit_fold,transform,trainmask,TRUTH
K='TLRPFSW'
D=H/'tables'
features=dict(zip(K,['開始無音時間','平均連続発話時間','内部発話割合','平均ポーズ長','ポーズ頻度','平均話速','話速のばらつき']))
def save(name,z):pd.DataFrame(z).to_csv(D/(name+'.csv'),index=False,mode='x',encoding='utf-8-sig')
def get(n):return pd.read_csv(D/(n+'.csv'))
def holm(v):
    p=np.array(v)
    ix=p.argsort()
    return np.minimum(1,np.maximum.accumulate(p[ix]*np.arange(len(p),0,-1)))[ix.argsort()]
def raw(d):
    d=d.copy()
    d['T']=d.onset
    d['L']=d.run_mean
    d['R']=d.ratio
    d['P']=d.pause_mean
    d['F']=60*(d.runs-1)/d.speech_span_seconds
    np.testing.assert_allclose(d.R,1-d.F*d.P/60,rtol=0,atol=1e-12)
    np.testing.assert_allclose(d.R,d.L*(d.F/60+1/d.speech_span_seconds),rtol=0,atol=1e-12)
    return d
def subsets(k):
    return [''.join(s) for i in range(1,len(k)+1) for s in combinations(k,i)]
def pairmat(d,cols):
    b=d[d.condition=='main'].set_index(['id','q'],verify_integrity=True)
    stack=lambda qs: b.loc[[(i,q) for i in IDS for q in qs],list(cols)].to_numpy(float)
    return stack([f'q{i}' for i in range(1,7)]),np.repeat(stack(['normal']),6,axis=0)
