from models import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,confusion_matrix
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import LeaveOneGroupOut
z=get('seven')
assert z.sha.nunique()==420 and len(z)==420
assert np.isfinite(z[list(K)]).all().all()
p=get('main_predictions')
m=get('main_metrics')
assert len(m)==259 and len(p)==32*259
for row in m.itertuples():
    q=p[(p['mode']==row.mode)&(p.key==row.key)].set_index('id').loc[IDS]
    assert (q.truth==q.pred).sum()==row.correct
    assert abs(f1_score(q.truth,q.pred,average='macro')-row.macro_f1)<1e-11
    assert row.low_correct+row.mid_correct+row.high_correct==row.correct
pred=get('main_chosen')
g=get('main_inner')
for x in pred.itertuples():
    u=g[(g['mode']==x.mode)&(g.id==x.id)].copy()
    assert len(u)==127
    if x.scope=='nested6':u=u[~u.key.str.contains('P')]
    assert x.inner_correct==u.correct.max()
    assert x.inner_f1>=u.loc[u.correct==x.inner_correct,'f1'].max()-1e-11
a,n=pairmat(z,K)
q=z[(z.condition=='main')&(z.q!='normal')].sort_values(['id','q'])
with np.load(H/'cache/main.npz') as f:
    pp=f['p'];keys=list(f['keys'])
    assert len(keys)==127 and len(set(keys))==127
    assert sum('P' not in k for k in keys)==63
    assert np.allclose(f['rep'].sum(-1),1)
    assert np.allclose(pp.sum(-1),1)
    assert np.isfinite(f['inner']).sum()==32*31*127*3
    ix=np.arange(32)
    assert np.isnan(f['inner'][ix,:,ix]).all()
diff=[]
for tr,te in LeaveOneGroupOut().split(a,TRUTH,groups=q.id.to_numpy()):
    assert len(tr)==186 and len(te)==6
    i=int(te[0]//6)
    eps=np.maximum(.001,np.median(abs(n[tr]),axis=0)*.1)
    xx=(a-n)/(abs(n)+eps)
    for j in range(6):
        mask=np.arange(j,168,6)
        xx[mask]-=np.median(xx[np.intersect1d(mask,tr)],axis=0)
    zz=RobustScaler().fit(xx[tr]).transform(xx)
    for k in ['R','F','RF','RPF','TL','TLR','TLRFSW',K]:
        x=zz[:,[K.index(u) for u in k]]
        lr=LogisticRegression(C=.1,class_weight='balanced',random_state=42,max_iter=3000)
        pr=lr.fit(x[tr],TRUTH[tr]).predict_proba(x[te])
        w=np.maximum(.05,np.diff(np.sort(pr)[:,-2:],axis=1).ravel())
        avg=np.average(pr,axis=0,weights=w)
        diff.append(abs(avg-pp[keys.index(k),i]).max())
assert max(diff)<1e-10
assert np.allclose(z.R,1-z.F*z.P/60)
print('PASS',len(m),len(p),len(diff),max(diff))
print(pred.groupby(['mode','scope','chosen']).size())
print(p.query('key=="RF" and mode=="fusion80"').groupby(['truth','pred']).size())
