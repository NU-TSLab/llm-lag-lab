from shared import *
from scipy.stats import binomtest
from sklearn.metrics import f1_score
data=np.load(H/'cache/out.npz')
p,rep,k=[data[t] for t in ('p','rep','keys')]
keys=k.tolist()
base=m.subsets('TLRPGD')
Y=m.Y
boot=np.random.default_rng(20261222).integers(32,size=(10000,32))
mets=[];preds=[];cms=[];effects=[];changes=[]
def pack(mode,key,prob,**extra):
    met,cm,z=m.stats(prob,Y,mode)
    assert abs(met['macro_f1']-f1_score(Y,z,average='macro'))<1e-10
    np.testing.assert_allclose(prob.sum(1),1,atol=1e-12)
    tag=dict(mode=mode,key=key)
    mets.append(dict(**tag,**met,**extra))
    for i,a,b,r in zip(m.IDS,Y,z,prob):
        preds.append(dict(**tag,id=i,truth=m.c.LABEL[a],pred=m.c.LABEL[b],**dict(zip(m.PROB,r))))
    cms.extend(dict(**tag,truth=m.c.LABEL[a],pred=m.c.LABEL[b],count=cm[a,b]) for a,b in np.ndindex(3,3))
    return z
txt=pack('text','text',m.Q)
for mode in m.modes:
    prob=m.apply(p,mode)
    cv=m.codes(m.apply(rep,mode),mode)
    nc,ff=m.metric(Y,cv)
    pred={k:pack(mode,k,prob[j],cv_mean=nc[:,j].mean(),cv_sd=nc[:,j].std(ddof=1)) for j,k in enumerate(keys)}
    for b in ['']+base:
        for ch in ('NVES' if b not in ['','TL','TLR','TLRPGD'] else ['N','V','E','S','NVE','n','v','e','W','Nn','Vv','Ee','SW']):
            z=pred[b+ch]
            old=pred[b] if b else txt
            diff=(z==Y).astype(int)-(old==Y).astype(int)
            up,dn=int(sum(diff>0)),int(sum(diff<0))
            lo,hi=np.quantile(diff[boot].mean(1)*100,[.025,.975])
            effects.append(dict(mode=mode,base=b or 'text',added=ch,delta=up-dn,improved=up,worse=dn,lo=lo,hi=hi,
                p=binomtest(up,up+dn).pvalue if up+dn else 1.,cv_delta=nc[:,keys.index(b+ch)].mean()-(nc[:,keys.index(b)].mean() if b else 14)))
            if b in ['TL','TLR','TLRPGD']:
                for j in np.flatnonzero(z!=old):
                    changes.append(dict(mode=mode,base=b,added=ch,id=m.IDS[j],truth=m.c.LABEL[Y[j]],before=m.c.LABEL[old[j]],after=m.c.LABEL[z[j]]))
e=pd.DataFrame(effects)
main=(e.base=='TL')&e.added.isin(list('NVE'))
e['holm']=e[main].groupby('mode').p.transform(m.holm)
g=e[e.base.isin(base)&e.added.isin(list('NVES'))]
av=g.groupby(['mode','added']).agg(mean=('delta','mean'),up=('delta',lambda x:sum(x>0)),equal=('delta',lambda x:sum(x==0)),down=('delta',lambda x:sum(x<0)),cv=('cv_delta','mean')).reset_index()
assert (av.up+av.equal+av.down==63).all()
prev=pd.read_csv(H.parent/'20261222_nine/tables/predictions.csv')
prev=prev[prev.key!='nested'].copy()
prev['key']=prev.key.map(lambda s: 'text' if s=='text' else ''.join(ch for ch in 'TLRPGDSWH' if ch in s))
df=pd.DataFrame(preds)
cross=df.merge(prev,on=['mode','key','id'],validate='one_to_one',suffixes=('','_prev'))
assert set(cross.key)=={'text',*base,*[k for k in keys if set(k)<=set('TLRPSWGDH')]}
assert len(cross)==(2*(cross.key.nunique()-1)+1)*32 and (cross.pred==cross.pred_prev).all()
err=max(abs(cross[v]-cross[v+'_prev']).max() for v in m.PROB)
assert err<1e-10
print('replay',len(cross),err)
mt=pd.DataFrame(mets)
selected=mt[mt.key.isin(['text','N','V','E','S','NVE','TL','TLN','TLV','TLE','TLS','TLNVE','TLR','TLRN','TLRV','TLRE','TLRS','TLRPGD','TLRPGDN','TLRPGDV','TLRPGDE','TLRPGDS','TLn','TLv','TLe','TLNn','TLVv','TLEe'])]
for key,z in [('metrics',mt),('predictions',df),('confusion',cms),('effects',e),('changes',changes),('mean_add',av),('selected',selected)]:save(key,z)
print(selected[['mode','key','correct','low_correct','mid_correct','high_correct','macro_f1','cv_mean']].round(3).to_string(index=False))
print(e[main].round(3))
print(av.round(3))
