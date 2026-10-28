"""Predeclared coarse nested comparison, not a nested test of the 20k search maximum."""
from run import *
COARSE=[dict(setting=f'n{i:03d}',alpha=a,cap_db=c,shift_db=s,gap_seconds=g,min_speech_seconds=n)
        for i,(a,c,s,g,n) in enumerate(itertools.product([.2,.35,.5],[20,30,40],[-3,-1,0,1],[.15,.35],[.06,.1]))]
def task(c):
    dest=OUT/'nested_coarse'/f'{c["setting"]}.npz'
    if dest.exists():return c['setting']
    v,qc=features(c)
    if v is None:
        np.savez_compressed(dest,valid=False);return c['setting']
    obj={'valid':True}
    for name,pop in [('old20',G['old']),('all28',G['ids'])]:
        inner=np.full((len(pop),len(pop),3),np.nan);outer=np.full((len(pop),3),np.nan)
        for i,pid in enumerate(pop):
            tr=np.flatnonzero(np.isin(G['who'],pop)&(G['who']!=pid));te=np.flatnonzero(G['who']==pid)
            x=np.c_[G['text'],prep(v,tr)];clf=m.classifier().fit(x[tr],G['y'][tr]);outer[i]=m.aggregate(m.probabilities(clf,x[te]))
        for i,j in itertools.combinations(range(len(pop)),2):
            tr=np.flatnonzero(np.isin(G['who'],pop)&~np.isin(G['who'],[pop[i],pop[j]]));te=np.flatnonzero(np.isin(G['who'],[pop[i],pop[j]]))
            x=np.c_[G['text'],prep(v,tr)];clf=m.classifier().fit(x[tr],G['y'][tr]);prob=m.probabilities(clf,x[te])
            inner[i,j]=m.aggregate(prob[G['who'][te]==pop[j]]);inner[j,i]=m.aggregate(prob[G['who'][te]==pop[i]])
        obj[name+'_inner']=inner;obj[name+'_outer']=outer
    np.savez_compressed(dest,**obj);return c['setting']
if __name__=='__main__':
    (OUT/'nested_coarse').mkdir(exist_ok=True)
    (OUT/'nested_coarse_grid.json').write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(),grid=COARSE,scope='Predeclared 144 coarse configurations. Does not validate the exhaustive fine search optimum.'),ensure_ascii=False,indent=2))
    with ProcessPoolExecutor(max_workers=2,initializer=init) as pool:
        for i,s in enumerate(pool.map(task,COARSE),1):
            if i%10==0:print('COARSE_NESTED',i,len(COARSE),flush=True)
