"""Validate model equivalence by solving the full whitened GLS system independently."""
import hashlib, json
import numpy as np
from analyze import MAP,HASH,HERE,read,dump

def main():
    j=json.loads((HERE/'validation.json').read_text())
    assert j['mapping_sha256']==hashlib.sha256(MAP.read_bytes()).hexdigest()==HASH
    a=read('theme_rates.csv');m=read('mixed_effects.csv');o=[]
    for (size,tag),g in a.groupby(['cohort_size','mapping'],sort=False):
        g=g[g.n_items>0]
        nt=g.question_id.nunique()
        assert len(g)==size*nt
        q=np.tile(np.eye(nt)[:,1:],(size,1))
        mat=np.c_[np.ones(len(g)),g.theme_within,g.theme_mean,q]
        for feature,m0 in m[(m.cohort_size==size)&(m.mapping==tag)].groupby('feature',sort=False):
            z=m0.set_index('effect'); v=z.loc['within']
            R=v.residual_var*np.eye(nt)+v.random_intercept_var*np.ones((nt,nt))
            c=np.linalg.cholesky(R)
            X=np.linalg.solve(c,mat.reshape(size,nt,-1)).reshape(size*nt,-1)
            y=np.linalg.solve(c,g[feature].to_numpy().reshape(size,nt,1)).ravel()
            vals=np.linalg.lstsq(X,y,rcond=None)[0][1:3]
            np.testing.assert_allclose(vals,z.loc[['within','between'],'estimate'].to_numpy(),atol=1e-9,rtol=0)
            o.append(float(np.max(np.abs(vals-z.loc[['within','between'],'estimate'].to_numpy()))))
    p=read('middle_all_predictions.csv')
    assert all(len(g)==162 for _,g in p.groupby(['cohort_size','mapping']))
    z=read('middle_audio_error_summary.csv')
    assert len(z.query('cohort_size==28 and mapping=="high"'))==5
    assert len(z.query('cohort_size==32 and mapping=="high"'))==6
    dump('independent_gls_check.json',dict(n_full_gls_fits=len(o),max_slope_difference=max(o),tolerance=1e-9,mapping_hash_match=True))
    print('Verified orthogonal mixed-model slopes against full whitened GLS',len(o),max(o),flush=True)

if __name__=='__main__':main()
