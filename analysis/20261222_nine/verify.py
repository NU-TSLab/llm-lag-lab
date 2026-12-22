from run import H,K,m,np,pd
from sklearn.metrics import confusion_matrix
def get(t):
    return pd.read_csv(H/'tables'/(t+'.csv'))
x=get('predictions')
a=get('metrics').set_index(['mode','key'],verify_integrity=True)
assert len(x)==1025*32 and len(a)==1025
cms=get('confusion').set_index(['mode','key','truth','pred']).sort_index()
for (mode,k),b in x.groupby(['mode','key']):
    b=b.set_index('id',verify_integrity=True).loc[m.IDS]
    assert np.array_equal(b.truth,m.c.LABEL[m.Y])
    assert sum(b.truth==b.pred)==a.loc[(mode,k),'correct']
    cm=confusion_matrix(b.truth,b.pred,labels=m.c.LABEL)
    for i,j in np.ndindex(3,3):
        assert cm[i,j]==cms.loc[(mode,k,m.c.LABEL[i],m.c.LABEL[j]),'count']
with np.load(H/'cache/nine.npz') as f:
    keys=f['keys'].tolist()
    proba=f['inner']
    outer=f['p']
chosen=get('nested').set_index(['mode','id'])
for mode in m.modes:
    cases=x[(x['mode']==mode)&(x.key=='nested')].set_index('id')
    for i,who in enumerate(m.IDS):
        tr=np.arange(32)!=i
        prob=proba[i][:,tr]
        if mode=='fusion80':
            prob=.8*prob+.2*m.Q[tr]
        pred=prob.argmax(2)
        if mode=='fusion80':
            pred[((prob.max(2,keepdims=True)-prob)<=1e-13).sum(2)>1]=1
        conf=np.array([np.bincount(row+3*m.Y[tr],minlength=9).reshape(3,3) for row in pred])
        count=conf.trace(axis1=1,axis2=2)
        f1=(2*conf.diagonal(axis1=1,axis2=2)/(conf.sum(1)+conf.sum(2))).mean(1)
        j=sorted(range(511),key=lambda n:(-count[n],-round(f1[n],13),len(keys[n])))[0]
        assert chosen.loc[(mode,who),'chosen']==keys[j]
        np.testing.assert_allclose(cases.loc[who,m.PROB].to_numpy(float),m.apply(outer[j,i],mode,m.Q[i]),atol=1e-12)
    for ch in K:
        pairs=get('steps')
        pairs=pairs[(pairs['mode']==mode)&(pairs.added==ch)]
        assert pairs.base.nunique()==255
        for p in pairs.itertuples():
            assert set(p.new)==set(p.base)|{ch} and ch not in p.base
            assert a.loc[(mode,p.new),'correct']-a.loc[(mode,p.base),'correct']==p.delta
print("OK: 32800 predictions, 1025 matrices, 64 nested selections, 4590 additions")
