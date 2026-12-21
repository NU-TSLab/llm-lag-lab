from base import *
def corrdiff(d):
    x=np.concatenate([d,-d],axis=-1)
    r=rankdata(x,axis=-1)
    n=d.shape[-1]
    return (r[...,:n].mean(-1)-r.mean(-1))/np.maximum(r.std(-1),1e-14)
def pilot(x,cols,name):
    report=[];per=[];mat=[];omit=[]
    for selected in [10,14]:
        sample=x[x.condition!='main'].copy()
        if selected==10:sample=sample[sample.selected]
        for k in cols:
            v=sample.pivot(index=['id','q'],columns='condition',values=k).dropna()
            m=v.groupby('id').mean()
            assert len(m)==selected
            delta=(m.easy-m.difficult).to_numpy()
            par=dict(n=selected,feature=k)
            per.extend(dict(**par,id=i,easy=g.easy,difficult=g.difficult,delta=g.easy-g.difficult,pairs=len(v.loc[i])) for i,g in m.iterrows())
            rng=np.random.default_rng(20261221)
            ds=delta[rng.integers(selected,size=(10000,selected))]
            signs=np.array(list(product([-1,1],repeat=selected)))
            p=(np.abs(signs@delta)>=abs(delta.sum())-1e-11).mean()
            rr=corrdiff(delta)
            assert abs(rr-spearmanr(np.r_[delta,-delta],np.repeat([1,0],selected)).statistic)<1e-10
            lo,hi=np.quantile(corrdiff(ds),[.025,.975])
            omit1=[corrdiff(np.delete(delta,t)) for t in range(selected)]
            omitq=[]
            for q in map(str,range(1,8)):
                z=v.loc[v.index.get_level_values('q')!=q].groupby('id').mean()
                omitq.append(corrdiff((z.easy-z.difficult).to_numpy()))
                omit.append(dict(**par,q=q,rho=omitq[-1]))
            report.append(dict(**par,pairs=len(v),easy=m.easy.mean(),technical=m.difficult.mean(),mean_difference=delta.mean(),
              easy_greater=(delta>0).sum(),tech_greater=(delta<0).sum(),rho=rr,lo=lo,hi=hi,p_mean=p,
              min_leave1=min(omit1),max_leave1=max(omit1),min_leaveq=min(omitq),max_leaveq=max(omitq)))
        for typ,tbl in [('person_differences',pd.DataFrame(per).query('n==@selected').pivot(index='id',columns='feature',values='delta')),
                        ('answers',sample[list(cols)])]:
            mat.extend(dict(n=selected,level=typ,**row) for row in tbl.corr(method='spearman').rename_axis('variable').reset_index().to_dict('records'))
    z=pd.DataFrame(report)
    z['holm']=z.groupby('n').p_mean.transform(holm)
    print(z.round(4).to_string(index=False))
    for lab,g in [('',z),('_people',per),('_matrix',mat),('_omit',omit)]:save(name+lab,g)
if __name__=='__main__':
    if 'timing' in sys.argv:pilot(raw(get('vad')),'TLRPF','timing')
    else:pilot(get('seven'),K,'pilot')
