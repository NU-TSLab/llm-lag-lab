"""Post-hoc diagnostics: incremental audio features, cases, and training influence."""
from argparse import ArgumentParser
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from evaluate import (HERE, N, IDS, Y, LABEL, PROB, TRUTH, LOPO_TR, trainmask, source,
                      correction, transform, fit_fold, SUBS, c, write)
from extra_correlations import fixed_mask, change_runs

IN=HERE/'results'
OUT=HERE/'判定の変化'
K=('TL','TLR','TLM','TLP','TLRMP')
CORE_COLUMNS=['onset','run_mean','ratio','pause_median','long_pause_fraction']
FEATURES='TLRMP'


def weight_of(p):
    ordered=np.sort(p,axis=1)
    w=np.maximum(ordered[:,-1]-ordered[:,-2],.05)
    return w/w.sum()


def gap(p,positive,negative):
    return p[...,positive]-p[...,negative]


def load():
    d=pd.read_csv(IN/'ペロブスカイト_回答別特徴.csv')
    assert np.array_equal(d.participant_id.to_numpy(),np.repeat(IDS,6))
    a=d[CORE_COLUMNS].to_numpy()
    n=d[['normal_'+k for k in CORE_COLUMNS]].to_numpy()
    arch=pd.read_csv(IN/'被験者別予測.csv').query("route=='fixed' and mode=='audio'").set_index(['key','id'],verify_integrity=True)
    return d,a,n,arch


def model_fit(raw,tr,cols):
    return c.lr().fit(raw[tr][:,cols],TRUTH[tr])


def cases(d,a,n,arch):
    details=[];answers=[]; singles=[]; summarize=[]; fold_value=[]
    for i,tr in enumerate(LOPO_TR):
        mask=trainmask(tr)
        v=correction(tr,a,n)
        x=transform(v,mask)[0]
        j=slice(6*i,6*i+6)
        y=Y[i]
        fold_value.append(v[j].mean(axis=0))
        xb=x[j,:]
        q=d.question_id.iloc[j].to_numpy()
        base_model=model_fit(x,mask,SUBS['TL'])
        b=base_model.predict_proba(xb[:,SUBS['TL']])
        bp=weight_of(b)@b
        s=arch.loc[('TL',IDS[i])]
        np.testing.assert_allclose(s[PROB].to_numpy(float),bp,rtol=0,atol=1e-10)
        for key in K[1:]:
            cols=SUBS[key]
            alt_model=model_fit(x,mask,cols)
            z=xb[:,cols].copy()
            u=alt_model.predict_proba(z)
            w=weight_of(u);up=w@u
            s=arch.loc[(key,IDS[i])]
            np.testing.assert_allclose(s[PROB].to_numpy(float),up,rtol=0,atol=1e-10)
            # Counterfactual at the already-fitted training median. Do not re-fit.
            # We separately show aggregation with the original and recomputed weights.
            mid=z.copy(); mid[:,2:]=0.
            cf=alt_model.predict_proba(mid)
            cp=w@cf
            cp_reweight=weight_of(cf)@cf
            p1,p2=np.argmax(bp),np.argmax(up)
            target=p2 if p2!=y else np.argsort(up)[-2]
            h=gap(bp,y,target);g=gap(up,y,target);h0=gap(cp,y,target)
            kind='bad' if p1==y!=p2 else 'good' if p2==y!=p1 else 'wrong_both' if p1!=y and p2!=y else 'both_right'
            metadata=dict(id=IDS[i],cohort=d.cohort.iloc[6*i],key=key,truth=LABEL[y],comparison=kind,rival=LABEL[target])
            details.append(dict(**metadata,base_label=LABEL[p1],added_label=LABEL[p2],median_label_fixed_weight=LABEL[cp.argmax()],
                median_label_reweight=LABEL[cp_reweight.argmax()],
                margin_base=h,margin_add=g,margin_neutralized=h0,margin_change=g-h,direct_added_effect=g-h0,
                model_remainder=h0-h,margin_neutralized_reweight=gap(cp_reweight,y,target)))
            for k in range(6):
                extra={f+'_'+key0:arr[k,FEATURES.index(f)] for f in key[2:]
                       for key0,arr in [('raw',a[j]),('normal',n[j]),('corrected',v[j]),('normalized',xb)]}
                answers.append(dict(**metadata,q=q[k],weight_with_feature=w[k],base_answer_margin=gap(b,y,target)[k],
                     after_answer_margin=gap(u,y,target)[k],neutralized_answer_margin=gap(cf,y,target)[k],
                     direct_contribution_weighted=w[k]*(gap(u,y,target)[k]-gap(cf,y,target)[k]),**extra))
                if kind=='bad':
                    one=u.copy()
                    one[k]=cf[k]
                    fixed=w@one
                    moved=weight_of(one)@one
                    singles.append(dict(**metadata,q=q[k],original_margin=g,single_replacement_margin=gap(fixed,y,target),
                                        single_replacement_label=LABEL[fixed.argmax()],
                                        reweighted_margin=gap(moved,y,target),reweighted_label=LABEL[moved.argmax()]))
    cases=pd.DataFrame(details)
    write(OUT,'被験者ごとの判定と中央値置換.csv',cases)
    write(OUT,'回答ごとの寄与と実測値.csv',answers)
    write(OUT,'誤分類例を1回答ずつ中央値置換.csv',singles)
    for key,w in cases.groupby('key'):
        z=w.loc[w.comparison.eq('bad')]
        s=w.loc[w.comparison.eq('good')]
        summarize.append(dict(key=key,better=len(s),worse=len(z),class_changes=int(sum(w.base_label!=w.added_label)),
                              worse_with_neg_direct=int(sum(z.direct_added_effect<0)),
                              worse_restored_median=int(sum(z.median_label_fixed_weight==z.truth)),
                              worse_restored_median_reweight=int(sum(z.median_label_reweight==z.truth))))
    write(OUT,'追加特徴ごとの判定変化.csv',summarize)
    return cases,np.array(fold_value)


def train_influence(cases,a,n):
    z=cases.loc[cases.comparison.eq('bad')].copy()
    out=[]
    for i,tr in enumerate(LOPO_TR):
        hit=z.loc[z.id.eq(IDS[i])]
        if hit.empty:
            continue
        for j in tr:
            train=tr[tr!=j]
            mask=trainmask(train)
            x=transform(correction(train,a,n),mask)[0]
            p=int(fit_fold(x,mask,[i],SUBS['TL'])[0].argmax())
            for r in hit.itertuples():
                q=int(fit_fold(x,mask,[i],SUBS[r.key])[0].argmax())
                out.append(dict(id=IDS[i],key=r.key,removed_from_training=IDS[j],
                                truth=LABEL[Y[i]],label_base=LABEL[p],label_added=LABEL[q],
                                restore_added=q==Y[i],base_remains_correct=p==Y[i]))
    out=pd.DataFrame(out)
    write(OUT,'学習側を1人除いた診断.csv',out)
    agg=out.groupby(['key','id']).agg(tested=('restore_added','size'),
             added_restored=('restore_added','sum'),base_correct=('base_remains_correct','sum')).reset_index()
    write(OUT,'学習側除外の被験者別集計.csv',agg)
    who=out.groupby('removed_from_training',as_index=False).agg(
        n=('restore_added','size'),restored=('restore_added','sum')).sort_values('restored',ascending=False)
    write(OUT,'学習側の除外者ごとの集計.csv',who)


def associations(d,v):
    _,_,paper,y=source.load_d()
    r=rankdata(v,axis=0)
    s=rankdata(paper)
    cohort=d.cohort.to_numpy()[::6]
    g=np.column_stack([cohort==k for k in np.unique(cohort)]).astype(float)
    out=[]
    for j,k in enumerate(FEATURES):
        x=r[:,j]
        if j>1:
            cov=np.c_[g,r[:,:2]]
        else:
            cov=g
        xt=x-cov@np.linalg.lstsq(cov,x,rcond=None)[0]
        st=s-cov@np.linalg.lstsq(cov,s,rcond=None)[0]
        out.append(dict(feature=k,rho=float(np.corrcoef(x,s)[0,1]),partial_rho=float(np.corrcoef(xt,st)[0,1]),
            control='cohort+T+L' if j>1 else 'cohort',
            median_low=np.median(v[y==0,j]),median_mid=np.median(v[y==1,j]),median_high=np.median(v[y==2,j])))
    write(OUT,'筆記得点と特徴量の関係.csv',out)


def representative_vad():
    # Use the existing fixed-VAD frame arrays, never alter an original recording.
    p=source.LEGACY
    mapping=pd.read_csv(p/'recording_map.csv').set_index(['participant_id','question_id'])
    values=np.load(p/'energy_cache.npz')
    rows=[]
    for pid,q in [('P024','q3'),('P012','q2'),('P011','q5'),('P016','q2')]:
        r=mapping.loc[(pid,q)]
        for kind,col in [('answer','answer'),('usual_conversation','baseline')]:
            db=values[f'r{r[col]}']
            mask=fixed_mask(db)
            intervals=change_runs(mask)
            inside=[(i,j) for i,j in change_runs(~mask) if i>intervals[0][0] and j<intervals[-1][1]]
            gaps=np.array([(j-i)*.01 for i,j in inside])
            rows.append(dict(id=pid,q=q,recording=kind,vad_segments=len(intervals),n_pauses=len(gaps),
                        pauses_over_half=int(sum(gaps>=.5)),median_pause=float(np.median(gaps)) if len(gaps) else 0.,
                        pause_times_seconds=';'.join(f'{i*.01:.2f}–{j*.01:.2f}' for i,j in inside)))
    write(OUT,'代表事例の発話区間診断.csv',rows)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    OUT=args.out.resolve()
    assert OUT.parent==HERE
    OUT.mkdir(mode=0o700)
    d,a,n,arch=load()
    result,feat=cases(d,a,n,arch)
    train_influence(result,a,n)
    associations(d,feat)
    representative_vad()
