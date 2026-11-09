from common import *
from sklearn.metrics import roc_auc_score
import soundfile as sf

def main():
    d=Data();target=(d.cohort=='new8').astype(int);quality=pd.read_csv(ROOT/'20261107/vad_listening_audit/recording_quality.csv').set_index('recording')
    sources=pd.read_csv(ROOT/'20261028/extended_vad_search/source_hashes_private.csv');formats=[]
    for r in sources.itertuples():
        info=sf.info(r.path);formats.append(dict(recording=r.recording,samplerate=info.samplerate,channels=info.channels,subtype=info.subtype))
    csv_new('cohort/recording_formats.csv',formats)
    raw=d.v[d.g['aidx']];baseline=d.v[d.g['nidx']]
    qa=quality.loc[d.g['aidx']]
    qx=np.c_[np.log1p(qa.duration.to_numpy()),np.log(np.maximum(qa.rms.to_numpy(),1e-12)),qa.peak.to_numpy(),qa.clipped_fraction.to_numpy()]
    families=['raw_answer3','relative_answer3','relative_q_content_residual','baseline3','quality4']
    matrices={};pred={f:np.zeros(28) for f in families}
    for person in range(28):
        train=tuple(i for i in range(28) if i!=person);tr=d.rows(train);te=d.person_rows[person]
        relative=a.r.prep(d.v,tr);residual=relative.copy()
        for q in range(6):
            for grade in range(3):
                fit=tr[(d.q[tr]==q)&(d.y[tr]==grade)];ix=(d.q==q)&(d.y==grade)
                center=np.median(relative[fit],axis=0) if len(fit) else np.median(relative[tr[d.q[tr]==q]],axis=0)
                residual[ix]-=center
        features=dict(raw_answer3=raw,relative_answer3=relative,relative_q_content_residual=residual,baseline3=baseline,quality4=qx)
        for family,x in features.items():
            xx=make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(x[tr]).transform(x);matrices[(person,family)]=(tr,te,xx)
            clf=classifier().fit(xx[tr],target[d.who[tr]]);pred[family][person]=clf.predict_proba(xx[te])[:,1].mean()
    rows=[];summary=[];rng=np.random.default_rng(20261109)
    for family in families:
        p=pred[family];auc=roc_auc_score(target,p);boot=[]
        for _ in range(3000):
            ix=np.r_[rng.choice(d.old,len(d.old),replace=True),rng.choice(d.new,len(d.new),replace=True)];boot.append(roc_auc_score(target[ix],p[ix]))
        lo,hi=np.quantile(boot,[.025,.975]);summary.append(dict(family=family,auc=float(auc),ci_low=float(lo),ci_high=float(hi),accuracy=float(np.mean((p>=.5)==target)),
            n_people=28,interpretation='Cohort predictability, not evidence that new8 are bad or that recording differences cause comprehension errors.'))
        for i in range(28):rows.append(dict(family=family,participant_id=d.ids[i],cohort=d.cohort[i],p_new8=float(p[i])))
    csv_new('cohort/predictions.csv',rows)
    null=[];start=time.monotonic()
    for n in range(999):
        shuffled=rng.permutation(target)
        for family in families:
            p=np.zeros(28)
            for person in range(28):
                tr,te,x=matrices[(person,family)];clf=classifier().fit(x[tr],shuffled[d.who[tr]])
                p[person]=clf.predict_proba(x[te])[:,1].mean()
            null.append(dict(iteration=n+1,family=family,auc=float(roc_auc_score(shuffled,p))))
        if (n+1)%100==0:print(f'cohort permutations {n+1}/999 {time.monotonic()-start:.1f}s',flush=True)
    nd=pd.DataFrame(null)
    for r in summary:
        z=nd[nd.family==r['family']].auc;r['fixed_family_permutation_p']=float((1+(z>=r['auc']).sum())/1000)
    csv_new('cohort/metrics.csv',summary);csv_new('cohort/permutations.csv',nd)
    # Descriptive matched Q x content cells: cohort differences with person-median support.
    desc=[]
    for q in range(6):
        for grade in range(3):
            for j,name in enumerate(a.r.F):
                ix=(d.q==q)&(d.y==grade);old=raw[ix&(d.frame.cohort.to_numpy()=='old20'),j];new=raw[ix&(d.frame.cohort.to_numpy()=='new8'),j]
                if len(old) and len(new):desc.append(dict(question_id=f'q{q+1}',answer_label=LABELS[grade],feature=name,n_old=len(old),n_new=len(new),old_median=float(np.median(old)),new_median=float(np.median(new))))
    csv_new('cohort/question_content_matched_descriptive.csv',desc)
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main()
