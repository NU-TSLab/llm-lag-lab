from models import *
seed=20261221
bs=np.random.default_rng(seed).integers(32,size=(10000,32))
def paired(v,b):
    d=(v==Y).astype(int)-(b==Y).astype(int)
    a,m=int(sum(d>0)),int(sum(d<0))
    lo,hi=np.quantile(d[bs].mean(1),[.025,.975])
    return dict(improved=a,harmed=m,delta=a-m,lo=lo,hi=hi,p=binomtest(a,a+m).pvalue if a+m else 1.)
def report(prefix):
    with np.load(H/'cache'/(prefix+'.npz')) as f:p,rep,inner,keys=[f[k] for k in ('p','rep','inner','keys')]
    keys=list(keys); hasinner=inner.size>0
    allkeys=keys[-1]
    overlap=get('overlap').set_index('id').loc[IDS].filename_match.to_numpy()
    texts=c.pick(Q)
    metrics=[];cases=[];cms=[];chosen=[];abl=[];gain=[];innerres=[];cv=[];person=[]
    def pack(mode,key,prob):
        m,cm,z=stats(prob,Y,mode)
        name=dict(mode=mode,key=key)
        metrics.append(dict(**name,**m,correct_nonmatch=int(sum((z==Y)&~overlap)),**paired(z,texts)))
        cases.extend(dict(**name,id=i,truth=c.LABEL[a],pred=c.LABEL[b],**dict(zip(PROB,r))) for i,a,b,r in zip(IDS,Y,z,prob))
        cms.extend(dict(**name,truth=c.LABEL[a],pred=c.LABEL[b],count=cm[a,b]) for a,b in np.ndindex(3,3))
        return z
    pack('text','text',Q)
    for mode in modes:
        single=apply(p,mode)
        pr=codes(single,mode)
        cvp=codes(apply(rep,mode),mode)
        nc,ff=metric(Y,cvp)
        for j,k in enumerate(keys):
            z=pack(mode,k,single[j])
            assert np.array_equal(z,pr[j])
            metrics[-1].update(cv_mean=nc[:,j].mean(),cv_sd=nc[:,j].std(ddof=1),cv_min=nc[:,j].min(),cv_max=nc[:,j].max(),cv_f1=ff[:,j].mean())
            for i in range(10):
                cv.append(dict(mode=mode,key=k,seed=seed+i,correct=nc[i,j],f1=ff[i,j],codes=''.join(map(str,cvp[i,j]))))
        for full in [allkeys,allkeys.replace('P',''),'TLR']:
            for rem in full:
                sub=full.replace(rem,'')
                a=keys.index(full);b=keys.index(sub)
                abl.append(dict(mode=mode,full=full,removed=rem,after=sub,full_correct=sum(pr[a]==Y),after_correct=sum(pr[b]==Y),
                        cv_delta=(nc[:,b]-nc[:,a]).mean(),**paired(pr[b],pr[a])))
                for j in np.flatnonzero(pr[a]!=pr[b]):
                    person.append(dict(mode=mode,full=full,removed=rem,id=IDS[j],truth=c.LABEL[Y[j]],before=c.LABEL[pr[a,j]],after=c.LABEL[pr[b,j]]))
        for u in allkeys:
            for a,k in enumerate(keys):
                if u in k:continue
                b=keys.index(''.join(t for t in allkeys if t in k+u))
                gain.append(dict(mode=mode,added=u,base=k,new=keys[b],delta=sum(pr[b]==Y)-sum(pr[a]==Y),cv_delta=(nc[:,b]-nc[:,a]).mean()))
        if not hasinner:continue
        for reduced in [False,True]:
            tag='nested6' if reduced else 'nested7'
            oof=np.zeros_like(Q)
            for i,tr in enumerate(LOPO_TR):
                count,f1=metric(Y[tr],codes(apply(inner[i][:,tr],mode,Q[tr]),mode))
                ix=max((j for j,k in enumerate(keys) if not reduced or 'P' not in k),
                       key=lambda j:(count[j],round(f1[j],13),-len(keys[j]),-j))
                oof[i]=single[ix,i]
                chosen.append(dict(mode=mode,scope=tag,id=IDS[i],chosen=keys[ix],inner_correct=count[ix],inner_f1=f1[ix]))
                if not reduced:
                    innerres.extend(dict(mode=mode,id=IDS[i],key=k,correct=n,f1=r) for k,n,r in zip(keys,count,f1))
            pack(mode,tag,oof)

    a=pd.DataFrame(abl)
    a['holm']=a.groupby(['mode','full']).p.transform(holm)
    m=pd.DataFrame(metrics)
    m['holm']=m[m.key.isin(keys)].groupby('mode').p.transform(holm)
    m['scope6']=m.key.isin([k for k in keys if 'P' not in k])
    m['n_features']=m.key.apply(lambda k: len(k) if k in keys else 0)
    g=pd.DataFrame(gain)
    sm=g.groupby(['mode','added']).agg(mean=('delta','mean'),median=('delta','median'),max=('delta','max'),min=('delta','min'),
        improved=('delta',lambda d:(d>0).sum()),same=('delta',lambda d:(d==0).sum()),worse=('delta',lambda d:(d<0).sum()),cv_mean=('cv_delta','mean')).reset_index()
    for name,v in [('metrics',m),('predictions',cases),('ablation',a),('confusion',cms),('steps',g),('step_summary',sm),('cv',cv),('ablation_people',person),('chosen',chosen),('inner',innerres)]:
        if len(v):save(prefix+'_'+name,v)
    print(m[m.key.isin(['T','L','F','P','R','TL','TLR',allkeys,'nested6','nested7'])][['mode','key','correct','cv_mean','macro_f1']])
    print(sm.round(2))
if __name__=='__main__':report(sys.argv[1])
