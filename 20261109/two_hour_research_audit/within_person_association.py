"""Descriptive additive person+question fixed-effects association, NOT out-of-person prediction."""
from common import *
from scipy.stats import t as student_t

def bh(p):
    p=np.asarray(p);order=np.argsort(p);out=np.zeros(len(p))
    out[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return out
def double_center(x,who,q,weight=None):
    x=np.asarray(x,float);x=x[:,None] if x.ndim==1 else x;w=np.ones(len(x)) if weight is None else weight
    grand=np.average(x,axis=0,weights=w);z=x.copy()
    for p in set(who):z[who==p]-=np.mean(x[who==p],axis=0)
    for question in range(6):z[q==question]-=np.average(x[q==question],axis=0,weights=w[q==question])
    return z+grand

def main():
    d=Data();profiles=pd.read_csv(OUT/'labels/profiles.csv').set_index(['participant_id','question_id'])
    raw=d.v[d.g['aidx']];audio=np.c_[np.log1p(raw[:,0]),np.log1p(raw[:,1]),raw[:,2],np.log1p(d.S),np.log1p(10*d.N/np.maximum(d.S,.01))]
    names=['log_onset','log_continuous','internal_ratio','log_activity','log_pause_frequency']
    z=np.c_[d.text,audio];z=(z-z.mean(0))/z.std(0)
    FE=np.c_[np.ones(168),np.eye(28)[d.who][:,1:],d.Q[:,1:]]
    X=np.c_[FE,z];rank=np.linalg.matrix_rank(X);bread=np.linalg.pinv(X.T@X);results=[];rng=np.random.default_rng(20261109)
    for profile in ['primary','technical_strict','core_tolerant','prior_ai']:
        y=np.array([LABELS.index(profiles.loc[(p,q),profile]) for p,q in zip(d.frame.participant_id,d.frame.question_id)],float)
        coef=np.linalg.lstsq(X,y,rcond=None)[0];residual=y-X@coef;meat=np.zeros((X.shape[1],X.shape[1]))
        for person in range(28):
            ix=d.who==person;u=X[ix].T@residual[ix];meat+=np.outer(u,u)
        cov=28/27*(167/(168-rank))*bread@meat@bread
        se=np.sqrt(np.maximum(np.diag(cov),0));tt=np.divide(coef,se,out=np.zeros_like(coef),where=se>0);pval=2*student_t.sf(abs(tt),27)
        # Algebraic check: balanced additive FE equals double-demeaned regression for numeric slopes.
        xd=double_center(z,d.who,d.q);yd=double_center(y,d.who,d.q).ravel()
        within=np.linalg.lstsq(xd,yd,rcond=None)[0];assert np.allclose(within,coef[-7:],atol=1e-8)
        boots=[]
        for _ in range(3000):
            chosen=rng.integers(0,28,28);multiplicity=np.bincount(chosen,minlength=28);w=multiplicity[d.who]
            xx=double_center(z,d.who,d.q,w);yy=double_center(y,d.who,d.q,w).ravel()
            beta=np.linalg.lstsq(xx*np.sqrt(w[:,None]),yy*np.sqrt(w),rcond=None)[0];boots.append(beta)
        bounds=np.quantile(boots,[.025,.975],axis=0)
        for j,name in enumerate(['sentence','vocabulary']+names):
            index=X.shape[1]-7+j
            results.append(dict(profile=profile,feature=name,coefficient=float(coef[index]),cluster_se=float(se[index]),cluster_t=float(tt[index]),cluster_p=float(pval[index]),
                person_bootstrap_low=float(bounds[0,j]),person_bootstrap_high=float(bounds[1,j]),n_people=28,n_answers=168,design_rank=int(rank),
                scope='Ordinal score0/1/2 treated equally spaced; person/question additive FE and two text controls. Descriptive association, not causal or unseen-person prediction.'))
        print(f'within-person profile {profile} complete',flush=True)
    result=pd.DataFrame(results);result['bh_q_28']=bh(result.cluster_p);csv_new('association/fixed_effects_results.csv',result)
    # Conditional multicollinearity of audio after FE and text.
    residualized=np.empty_like(audio)
    control=np.c_[FE,z[:,:2]]
    for j in range(5):residualized[:,j]=z[:,j+2]-control@np.linalg.lstsq(control,z[:,j+2],rcond=None)[0]
    vif=[]
    for j,name in enumerate(names):
        others=np.delete(residualized,j,axis=1);r=residualized[:,j]-others@np.linalg.lstsq(others,residualized[:,j],rcond=None)[0]
        vif.append(dict(feature=name,VIF=float(np.sum(residualized[:,j]**2)/max(1e-30,np.sum(r*r)))))
    csv_new('association/conditional_vif.csv',vif)
    print(result.query("profile=='primary'")[['feature','coefficient','cluster_p','person_bootstrap_low','person_bootstrap_high']].to_string(index=False))
if __name__=='__main__':main()
