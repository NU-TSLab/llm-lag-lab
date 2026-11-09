"""Does the audio association remain after transcript length and explicit nonanswer controls?"""
from common import *
from within_person_association import double_center,bh
from scipy.stats import t as student_t
import re

def main():
    d=Data();profiles=pd.read_csv(OUT/'labels/profiles.csv').set_index(['participant_id','question_id'])
    lengths=pd.read_csv(OUT/'text_length/input_features.csv')
    print('length input columns',list(lengths),flush=True)
    # Align by identifiers; never rely on the order of a separately written CSV.
    lengths=d.frame[['participant_id','question_id']].merge(lengths,on=['participant_id','question_id'],validate='one_to_one')
    raw=d.v[d.g['aidx']]
    audio=np.c_[np.log1p(raw[:,0]),np.log1p(raw[:,1]),raw[:,2],np.log1p(d.S),np.log1p(10*d.N/np.maximum(d.S,.01))]
    nchar=lengths.character_count.to_numpy(float)
    refusal=lengths.noanswer_phrase_present.to_numpy(float)
    names=['sentence','vocabulary','log_characters','explicit_nonanswer','log_onset','log_continuous','internal_ratio','log_activity','log_pause_frequency']
    z=np.c_[d.text,np.log1p(nchar),refusal,audio];z=(z-z.mean(0))/z.std(0)
    FE=np.c_[np.ones(168),np.eye(28)[d.who][:,1:],d.Q[:,1:]];X=np.c_[FE,z]
    rank=np.linalg.matrix_rank(X);bread=np.linalg.pinv(X.T@X);rng=np.random.default_rng(2026110902);results=[]
    for profile in ['primary','technical_strict','core_tolerant','prior_ai']:
        y=np.array([LABELS.index(profiles.loc[(p,q),profile]) for p,q in zip(d.frame.participant_id,d.frame.question_id)],float)
        coef=np.linalg.lstsq(X,y,rcond=None)[0];residual=y-X@coef;meat=np.zeros((X.shape[1],X.shape[1]))
        for person in range(28):
            ix=d.who==person;u=X[ix].T@residual[ix];meat+=np.outer(u,u)
        cov=28/27*(167/(168-rank))*bread@meat@bread;se=np.sqrt(np.maximum(np.diag(cov),0));pval=2*student_t.sf(np.divide(abs(coef),se,out=np.zeros_like(coef),where=se>0),27)
        xd=double_center(z,d.who,d.q);yd=double_center(y,d.who,d.q).ravel()
        assert np.allclose(np.linalg.lstsq(xd,yd,rcond=None)[0],coef[-len(names):],atol=1e-8)
        boots=[]
        for _ in range(3000):
            w=np.bincount(rng.integers(0,28,28),minlength=28)[d.who]
            xx=double_center(z,d.who,d.q,w);yy=double_center(y,d.who,d.q,w).ravel()
            boots.append(np.linalg.lstsq(xx*np.sqrt(w[:,None]),yy*np.sqrt(w),rcond=None)[0])
        bounds=np.quantile(boots,[.025,.975],axis=0)
        for j,name in enumerate(names):
            index=X.shape[1]-len(names)+j
            results.append(dict(profile=profile,feature=name,coefficient=coef[index],cluster_se=se[index],cluster_p=pval[index],bootstrap_low=bounds[0,j],bootstrap_high=bounds[1,j],rank=rank))
        print('length-controlled association',profile,flush=True)
    out=pd.DataFrame(results);out['bh_q_36']=bh(out.cluster_p);csv_new('association/length_controlled_results.csv',out)
    residualized=[];control=np.c_[FE,z[:,:4]]
    for j in range(5):
        col=z[:,4+j];residualized.append(col-control@np.linalg.lstsq(control,col,rcond=None)[0])
    r=np.stack(residualized,axis=1);vifs=[]
    for j,name in enumerate(names[4:]):
        err=r[:,j]-np.delete(r,j,axis=1)@np.linalg.lstsq(np.delete(r,j,axis=1),r[:,j],rcond=None)[0]
        vifs.append(dict(feature=name,VIF=np.sum(r[:,j]**2)/np.sum(err**2)))
    csv_new('association/length_controlled_vif.csv',vifs)
    print(out.query("profile=='primary'").to_string(index=False))
if __name__=='__main__':main()
