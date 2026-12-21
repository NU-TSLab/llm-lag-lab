from models import *
def correlations(d,cols,name):
    a,n=pairmat(d,cols)
    p=np.stack([((a-n)/(abs(n)+np.maximum(.001,.1*np.nanmedian(abs(n[trainmask(tr)]),axis=0))))[6*i:6*(i+1)] for i,tr in enumerate(LOPO_TR)])
    groups=get('overlap').set_index('id').loc[IDS].filename_match.to_numpy()
    rows=[];mat=[]
    for tag,z in [('raw',a.reshape(32,6,-1)),('relative',p)]:
        mean=np.nanmean(z,1)
        df=pd.DataFrame(mean,columns=list(cols))
        save(name+'_means_'+tag,df.assign(id=IDS,score=c.S,truth=c.LABEL[Y]))
        for level,u in [('people',df),('answers',pd.DataFrame(z.reshape(-1,len(cols)),columns=list(cols)))]:
            mat.extend(dict(stage=tag,level=level,**r) for r in u.corr(method='spearman').rename_axis('feature').reset_index().to_dict('records'))
        for j,k in enumerate(cols):
            v=mean[:,j]
            m=spearmanr(v,c.S,nan_policy='omit')
            valid=np.isfinite(v)
            def rho(mask):return spearmanr(v[mask],c.S[mask],nan_policy='omit').statistic
            drop=[rho(PS!=i) for i in PS]
            rows.append(dict(stage=tag,feature=k,n=valid.sum(),rho=m.statistic,p=m.pvalue,rho_nonmatch=rho(~groups),
                      min_drop=min(drop),max_drop=max(drop),**{t:np.nanmedian(v[Y==b]) for b,t in enumerate(['low','mid','high'])}))
    u=pd.DataFrame(rows)
    u['holm']=u.groupby('stage').p.transform(holm)
    save(name+'_corr',u);save(name+'_matrix',mat)
    print(u.round(3).to_string(index=False))
if __name__=='__main__':
    if 'timing' in sys.argv:correlations(raw(get('vad')),'TLRPF','timing32')
    else:correlations(get('seven'),K,'main')
