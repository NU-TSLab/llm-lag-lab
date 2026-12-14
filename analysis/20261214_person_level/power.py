"""Conditional power and measurement-error sensitivity for the high-confidence proxy."""
from person import CODE, ARCH, IDS, FEATURES, SEED, B, pd, np, require, save, pc_interval
from scipy.stats import t

P=CODE.parent/'20261212_item_link/tables'
grid=np.linspace(0,2,81)

def items():
    v=pd.read_csv(ARCH/'paper_item_matrix_anonymous.csv').set_index('participant_id').loc[IDS[:28],['Q1','Q2']].to_numpy(int)
    boot=np.random.default_rng(SEED+401).integers(len(v),size=(B,len(v)))
    def estimates(x):
        a,b=x[...,0],x[...,1]
        pm,qm=a.mean(-1),b.mean(-1)
        agr=(a==b).mean(-1); ea=pm*qm+(1-pm)*(1-qm)
        k=np.divide(agr-ea,1-ea,out=np.full_like(agr,np.nan),where=ea<1)
        d=np.sqrt(pm*(1-pm)*qm*(1-qm))
        phi=np.divide((a*b).mean(-1)-pm*qm,d,out=np.full_like(agr,np.nan),where=d>0)
        sb=np.divide(2*phi,1+phi,out=np.full_like(agr,np.nan),where=phi>-1)
        return [agr,k,phi,sb,pm,qm]
    obs,bs=estimates(v),estimates(v[boot])
    save('proxy_q1_item_agreement.csv',[dict(metric=k,value=x,ci_low=pc_interval(y)[0],ci_high=pc_interval(y)[1],
              valid_boot=np.isfinite(y).sum()) for k,x,y in zip(['agreement','kappa','phi','spearman_brown_formal','p_Q1','p_Q2'],obs,bs)])
    save('proxy_q1_crosstab.csv',[dict(Q1=a,Q2=b,n=int(np.sum(np.all(v==[a,b],axis=1)))) for a in (0,1) for b in (0,1)])
    orig=pd.read_csv(P/'theme_rates.csv').query('cohort_size==28 and mapping=="high"')
    save('proxy_theme_structure.csv',orig.groupby('question_id').agg(items=('n_items','first'),paper_items=('paper_items','first'),
                 distinct_observed_rates=('theme_rate','nunique'),mean_rate=('theme_rate','mean')).reset_index())
    matched=orig[orig.n_items.gt(0)].sort_values(['participant_id','question_id'])
    assert len(matched)==140 and matched.question_id.unique().tolist()==['q1','q2','q4','q5','q6']
    return matched

def dd(x):
    return x-x.mean(-1,keepdims=True)-x.mean(-2,keepdims=True)+x.mean((-2,-1),keepdims=True)

def decisions(p):
    ordered=np.sort(p,axis=-1)
    lim=np.max(np.where(ordered<=.05*np.arange(1,4)/3,ordered,-1),axis=-1)
    return p<=lim[...,None]

def simulate(mat):
    features=FEATURES[2:]
    x=dd(mat.theme_rate.to_numpy().reshape(28,5))
    y=mat[list(features)].to_numpy().T.reshape(3,28,5)
    n,k=x.shape; den=np.sum(x*x);z=dd(y/y.std((-1,-2),ddof=1)[:,None,None])
    obs=np.einsum('fnq,nq->f',z,x)/den
    old=pd.read_csv(P/'mixed_effects.csv').query('cohort_size==28 and mapping=="high" and family=="corrected" and effect=="within"').set_index('feature').loc[list(features)]
    np.testing.assert_allclose(obs,old.standardized,atol=1e-12,rtol=0)
    rg=np.random.default_rng(SEED+402)
    signs=rg.choice([-1,1],size=(6000,1,n,1))
    sim=dd((z-obs[:,None,None]*x)*signs)
    nulls=np.einsum('bfnq,nq->bf',sim,x)/den
    er=sim-nulls[:,:,None,None]*x
    se=np.sqrt(np.sum(np.sum(x*er,axis=-1)**2,axis=-1)*(n/(n-1))*((n*(k-1))/(n*(k-1)-k)))/den
    assert np.all(se>0)
    p0=2*t.sf(np.abs(nulls/se),df=n-1)
    rows=[];summary=[]
    for j,f in enumerate(features):
        cf=[]
        for b in grid:
            pair=[]
            for sg in (1,-1):
                p=p0.copy();p[:,j]=2*t.sf(abs((nulls[:,j]+sg*b)/se[:,j]),df=n-1)
                pair.append(decisions(p)[:,j].mean())
            cf.append(min(pair))
            rows.append(dict(feature=f,effect_sd_per_full=b,effect_sd_per_25pp=.25*b,power_pos=pair[0],power_neg=pair[1],power_min=min(pair)))
        keep=grid[np.array(cf)>=.8];mde=float(keep[0]) if len(keep) else np.nan
        r=old.loc[f]
        summary.append(dict(feature=f,estimated_sd_per_25pp=obs[j]*.25,observed_lo_per_25pp=.25*r.std_ci_low,
              observed_hi_per_25pp=.25*r.std_ci_high,observed_bh_q=r.q,mde80_per_25pp=mde*.25,
              null_rejection=decisions(p0)[:,j].mean(),null_any_rejection=decisions(p0).any(1).mean(),seed=SEED+402))
    save('within_power_summary.csv',summary);save('within_power_grid.csv',rows)

def attenuation():
    df=pd.read_csv(P/'margin_correlations.csv').query('cohort_size==28 and mapping=="high" and adjustment=="person_and_question"')
    rows=[]
    for z in df.itertuples():
        for R in [.2,.4,.6,.8,1.]:
            v,a,b=np.clip(np.array([z.r,z.ci_low,z.ci_high])/np.sqrt(R),-1,1)
            rows.append(dict(model=z.mode,assumed_reliability=R,observed_r=z.r,adjusted_r=v,
                 ci_low=a,ci_high=b,upper_positive=max(0,b),upper_magnitude=max(abs(a),abs(b))))
    save('attenuation_sensitivity.csv',rows)

if __name__=='__main__':
    require();simulate(items());attenuation()
