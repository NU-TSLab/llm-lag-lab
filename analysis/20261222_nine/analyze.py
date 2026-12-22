from run import H,K,names,save,m,np,pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score
Y,Q,ids,label=m.Y,m.Q,m.IDS,m.c.LABEL
text=m.c.pick(Q)
boot=np.random.default_rng(20261222).integers(32,size=(10000,32))
def paired(a,b):
    d=(a==Y).astype(int)-(b==Y).astype(int)
    u,v=int((d>0).sum()),int((d<0).sum())
    lo,hi=np.quantile(d[boot].mean(1)*100,[.025,.975])
    return dict(improved=u,worse=v,delta=u-v,lo_pp=lo,hi_pp=hi,p=binomtest(u,u+v).pvalue if u+v else 1.)

with np.load(H/'cache/nine.npz') as f:
    p,rep,inner,keys=[f[k] for k in ('p','rep','inner','keys')]
keys=keys.tolist()
assert keys==m.subsets(K) and len(keys)==511 and p.shape==(511,32,3)
metrics=[];cms=[];cases=[];steps=[];remove=[];chosen=[];cv=[]
def pack(mode,k,prob,extra=None):
    np.testing.assert_allclose(prob.sum(-1),1,atol=1e-10,rtol=0)
    st,cm,z=m.stats(prob,Y,mode)
    assert abs(f1_score(Y,z,average="macro")-st["macro_f1"])<1e-10
    tag=dict(mode=mode,key=k)
    metrics.append(dict(**tag,features='＋'.join(names[v] for v in k) if k in keys else k,
        size=len(k) if k in keys else 0,**st,**paired(z,text),**(extra or {})))
    cases.extend(dict(**tag,id=i,truth=label[a],pred=label[b],**dict(zip(m.PROB,r))) for i,a,b,r in zip(ids,Y,z,prob))
    cms.extend(dict(**tag,truth=label[a],pred=label[b],count=cm[a,b]) for a,b in np.ndindex(3,3))
    return z
pack('text','text',Q)
ix={k:j for j,k in enumerate(keys)}
for mode in m.modes:
    a=m.apply(p,mode)
    z=m.codes(a,mode)
    r=m.codes(m.apply(rep,mode),mode)
    nc,f1=m.metric(Y,r)
    counts,fs=m.metric(Y,z)
    for j,k in enumerate(keys):
        v=pack(mode,k,a[j],dict(cv_mean=nc[:,j].mean(),cv_sd=nc[:,j].std(ddof=1)))
        assert np.array_equal(v,z[j])
        for s in range(10):
            cv.append(dict(mode=mode,key=k,seed=20261221+s,correct=nc[s,j],f1=f1[s,j]))
    for ch in K:
        w=K.replace(ch,'')
        diff=paired(z[ix[w]],z[-1])
        remove.append(dict(mode=mode,removed=ch,feature=names[ch],full=counts[-1],after=counts[ix[w]],**diff,
            f1_change=fs[ix[w]]-fs[-1],cv_change=(nc[:,ix[w]]-nc[:,-1]).mean()))
        for j,k in enumerate(keys):
            if ch in k:continue
            both=''.join(x for x in K if x in k+ch)
            t=ix[both]
            steps.append(dict(mode=mode,added=ch,feature=names[ch],base=k,new=both,delta=counts[t]-counts[j],
                f1_delta=fs[t]-fs[j],cv_delta=(nc[:,t]-nc[:,j]).mean()))
    oof=np.zeros_like(Q)
    for i,tr in enumerate(m.LOPO_TR):
        tr=np.asarray(tr)
        assert np.isnan(inner[i,:,i]).all()
        score,mf=m.metric(Y[tr],m.codes(m.apply(inner[i][:,tr],mode,Q[tr]),mode))
        best=max(range(len(keys)),key=lambda j:(score[j],round(mf[j],13),-len(keys[j]),-j))
        oof[i]=a[best,i]
        chosen.append(dict(mode=mode,id=ids[i],chosen=keys[best],inner_correct=score[best],inner_f1=mf[best]))
    pack(mode,'nested',oof)
g=pd.DataFrame(steps)
sm=g.groupby(['mode','added','feature']).agg(mean=('delta','mean'),median=('delta','median'),
    improved=('delta',lambda x:(x>0).sum()),same=('delta',lambda x:(x==0).sum()),worse=('delta',lambda x:(x<0).sum()),
    mean_f1=('f1_delta','mean'),cv_delta=('cv_delta','mean')).reset_index()
sm['selected']=[sum(a['mode']==mode and ch in a['chosen'] for a in chosen) for mode,ch in zip(sm['mode'],sm.added)]
assert (sm[['improved','same','worse']].sum(axis=1)==255).all()
ab=pd.DataFrame(remove)
ab['holm']=ab.groupby('mode').p.transform(m.holm)
mt=pd.DataFrame(metrics)
mt['holm']=mt[mt['size']>0].groupby('mode').p.transform(m.holm)
rank=mt[mt['size']>0].sort_values(['mode','correct','macro_f1','size'],ascending=[True,False,False,True])
ca=pd.DataFrame(cases)
prev=m.get("main_predictions")
cross=ca.merge(prev,on=['mode','key','id'],validate='one_to_one',suffixes=('','_prev'))
assert len(cross)==127*32 and (cross.pred==cross.pred_prev).all() and (cross.truth==cross.truth_prev).all()
err=max(abs(cross[v]-cross[v+'_prev']).max() for v in m.PROB)
assert err<1e-10
print("cross",len(cross),err,len(ca))
for name,v in [('metrics',mt),('ranking',rank),('predictions',ca),('confusion',cms),('steps',g),('impact',sm),('drop_one',ab),('nested',chosen),('cv',cv)]:
    save(name,v)
print(mt[(mt.key.isin(['text','nested',K,'TLR','TL']))|(mt.correct>=25)][['mode','key','correct','low_correct','mid_correct','high_correct','macro_f1','cv_mean','holm']].round(4).to_string(index=False))
print(sm.round(3).to_string(index=False))
print(ab.round(4).to_string(index=False))
