"""Trace score boundaries, answer aggregation, and model contributions for one LOPO setting."""
import argparse
from itertools import combinations
from math import factorial
import json
from pathlib import Path
import warnings

from lopo32_evaluate import CORE, LABEL, OUT, PROB, TEXT, aggregate, edges, labels, points, save
from lopo_score_boundary_search import get_inputs
from lopo32_new_features import sha
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

FEATURES=tuple([*TEXT,*CORE]); IX=range(len(FEATURES))
SETS=[frozenset(ss) for j in range(6) for ss in combinations(IX,j)]


def fit(d, train, i, y):
    ix=np.repeat(train,6); te=slice(6*i,6*(i+1))
    t=d[TEXT].to_numpy(float); a=d[CORE].to_numpy(float); b=d[[f'normal_{k}' for k in CORE]].to_numpy(float)
    floor=np.maximum(.1*np.median(abs(b[ix]),axis=0),.001); av=(a-b)/(abs(b)+floor)
    for q in d.question_id.unique():
        past=(d.cohort.ne('added4')&d.question_id.eq(q)).to_numpy()
        av[past]-=np.median(av[past & ix],axis=0)
    x=np.c_[t,av]; y_train=np.repeat(y[train],6)
    prep=make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(x[ix])
    xt=prep.transform(x[te])
    clf=LogisticRegression(C=.1,penalty='l2',class_weight='balanced',max_iter=3000,random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning);clf.fit(prep.transform(x[ix]),y_train)
    assert list(clf.classes_)==[0,1,2]
    prob=clf.predict_proba(xt); person,w=aggregate(prob)
    return clf,xt,prob,person,w


def attribution(clf,xt,w,rival,true):
    # Exact five-feature Shapley evaluation using the training medians as reference.
    # Fix the observed answer weights so that the sum is exactly the recorded person-level contrast.
    batch=np.concatenate([xt*np.array([k in S for k in IX]) for S in SETS])
    p=clf.predict_proba(batch).reshape(len(SETS),len(w),3)
    values=dict(zip(SETS,(p[:,:,rival]-p[:,:,true])@w))
    base=values[frozenset()]; phi=np.zeros(5)
    for j in IX:
        for S in SETS:
            if j in S:continue
            k=len(S);phi[j]+=factorial(k)*factorial(4-k)/factorial(5)*(values[S|{j}]-values[S])
    assert np.isclose(base+phi.sum(),values[frozenset(IX)],atol=1e-12)
    return base,phi


def one(d, items, i, scope, known):
    n=len(items);train=np.arange(n)!=i
    w=points(items[train],'linear')[0];score=items@w
    cut=edges(score[train],'natural');y=labels(score,cut)
    clf,xt,prob,person,weights=fit(d,train,i,y)
    pid=d.iloc[i*6].participant_id;record=known.loc[(scope,pid)]
    np.testing.assert_allclose(person,record[PROB].to_numpy(float),atol=1e-10,rtol=0)
    assert np.isclose(score[i],record.score) and record.truth==LABEL[y[i]]
    pr=person.argmax();true=y[i];rival=np.argsort(person)[-2] if pr==true else pr
    base,phi=attribution(clf,xt,weights,rival,true)
    gap=person[rival]-person[true];assert np.isclose(base+sum(phi),gap)
    if true==rival:raise AssertionError('invalid rival')
    signs=(prob[:,rival]-prob[:,true]);harm=weights*signs;q=int(harm.argmax());weighted_max=int(weights.argmax())
    # For correctly classified cases, nearest cutoff is used. For errors, record also
    # the cutoff in the direction of the mistaken prediction (different for some middle cases).
    nearest=float(np.min(abs(cut-score[i]))); directional=float(abs(cut[true-1 if pr<true else true]-score[i])) if pr!=true else np.nan
    subsets=sum(int(np.argmax(weights[list(S)]@prob[list(S)])==true) for k in range(1,7) for S in combinations(range(6),k))
    equal=prob.mean(0); without=np.delete(weights,q)@np.delete(prob,q,axis=0)/(1-weights[q]); without_max=np.delete(weights,weighted_max)@np.delete(prob,weighted_max,axis=0)/(1-weights[weighted_max])
    stats=dict(scope=scope,participant_id=pid,score=score[i],lower=cut[0],upper=cut[1],nearest_boundary=nearest,
        distance_to_error_boundary=directional,truth=LABEL[true],prediction=LABEL[pr],correct=pr==true,
        model_support_gap=(np.sort(person)[-1]-np.sort(person)[-2]),contrast_class=LABEL[rival],rival_minus_truth=gap,
        median_feature_baseline=base,**{f'contrib_{k}':v for k,v in zip(FEATURES,phi)},
        equal_weight=LABEL[equal.argmax()],remove_most_harmful=LABEL[without.argmax()],remove_max_weight=LABEL[without_max.argmax()],
        most_harmful_q=f'q{q+1}',most_harmful_q_weight=weights[q],most_harmful_q_contrast=harm[q],
        max_weight_q=f'q{weighted_max+1}',max_weight=weights[weighted_max],n_subsets_recovers_true=subsets,
        n_answers_prefers_truth=int((prob.argmax(1)==true).sum()),**dict(zip(PROB,person)))
    answer=[]
    for z in range(6):
        answer.append(dict(scope=scope,participant_id=pid,question=f'q{z+1}',truth=LABEL[true],
            prediction=LABEL[prob[z].argmax()],weight=weights[z],weighted_rival_minus_truth=harm[z],
            **dict(zip(PROB,prob[z])),**{f'z_{k}':x for k,x in zip(FEATURES,xt[z])}))
    return stats,answer,prob


def main(source,out):
    root=source.parent
    watched=[source/name for name in ('features_192_answers.csv','paper_item_matrix_anonymous.csv',
        'participant_probabilities.csv','answer_probabilities.csv','fold_scoring_and_preprocessing.csv')]+[root/'matched_legacy28'/name for name in ('participant_probabilities.csv','fold_scoring.csv')]
    original={p:sha(p) for p in watched}
    d,_=get_inputs(source);ids=d.participant_id.unique()
    x=pd.read_csv(watched[1]).set_index('participant_id').loc[ids,[f'Q{i}' for i in range(1,26)]].to_numpy(float)
    a=pd.read_csv(source/'participant_probabilities.csv').query('scope=="strict32" and scoring=="linear" and boundary=="natural" and mode=="early"')
    b=pd.read_csv(root/'matched_legacy28/participant_probabilities.csv').query('scope=="strict28" and scoring=="linear" and boundary=="natural" and mode=="early"')
    ref=pd.concat([a,b]).set_index(['scope','participant_id'],verify_integrity=True)
    refans=pd.read_csv(source/'answer_probabilities.csv').query('scope=="strict32" and scoring=="linear" and boundary=="natural" and mode=="early"').set_index(['participant_id','question_id']).sort_index()
    boundaries={n:pd.read_csv(path).query('scope==@scope and scoring=="linear" and boundary=="natural"').set_index('participant_id',verify_integrity=True)
                for n,scope,path in [(32,'strict32',watched[4]),(28,'strict28',watched[6])]}
    results=[];answers=[]
    for n in (28,32):
        for i in range(n):
            q,row,prob=one(d.iloc[:n*6].reset_index(drop=True),x[:n],i,f'strict{n}',ref)
            prev=boundaries[n].loc[q['participant_id']]; assert np.allclose([q['lower'],q['upper']],[prev.lower,prev.upper])
            if n==32:
                r=refans.loc[q['participant_id']]; np.testing.assert_allclose(prob,r[PROB].to_numpy(float),rtol=0,atol=1e-10)
                np.testing.assert_allclose([a['weight'] for a in row],r.weight.to_numpy(),rtol=0,atol=1e-10)
            results.append(q);answers.extend(row)
    res=pd.DataFrame(results)
    pairs=res.query('scope=="strict28"').merge(res.query('scope=="strict32"'),on='participant_id',suffixes=('_28','_32'),validate='one_to_one')
    assert len(pairs)==28 and res.query('scope=="strict32" and not correct').participant_id.nunique()==9
    changed=pairs[pairs.correct_28.ne(pairs.correct_32)].copy();assert len(changed)==6
    frozen=[]
    for rr in changed.itertuples():
        pid=rr.participant_id;i=int(np.flatnonzero(ids==pid)[0]);full=np.arange(32)!=i;old=np.arange(28)!=i
        old_weights=points(x[:28][old],'linear')[0]; s=x@old_weights; cut=edges(s[:28][old],'natural'); yl=labels(s,cut)
        assert LABEL[yl[i]]==rr.truth_28 and np.allclose(cut,[rr.lower_28,rr.upper_28])
        _,_,_,p,_=fit(d,full,i,yl)
        frozen.append(dict(participant_id=pid,truth_28=rr.truth_28,prediction_28=rr.prediction_28,
            prediction_add4_under_old_scoring=LABEL[p.argmax()],truth_32=rr.truth_32,prediction_32=rr.prediction_32,
            **{f'with_added4_frozen_{key}':v for key,v in zip(PROB,p)}))
    assert all(sha(p)==s for p,s in original.items())
    out.mkdir(parents=True,exist_ok=False)
    for name,data in [('participant_boundary_and_attribution',res),('answer_support',answers),('paired_28_to_32',pairs),('changed_six_frozen_rule',frozen)]:
        save(data,out/f'{name}.csv')
    (out/'protocol.json').write_text(json.dumps(dict(scope='linear/natural/early, strict28 and strict32',
        masks='Every combination of retaining the participant feature value or its training median; exact Shapley, fixed six-answer weights',
        units='probability-gap units; positive favors the reference rival versus truth, negative favors truth',
        distance='Absolute difference to the nearer and to the error-direction score cut, both from the applicable held-out fold',
        subset_audit='All 63 nonempty sets of answers using existing weights re-normalized, not a deployment rule',
        frozen='For six paired flips, train 31 using the 27-person score weighting and cutoffs on all participants, including the 4 newly added; standardization and acoustic correction are recomputed.',
        limitations='Predictive model counterfactual under a particular reference, not proof of causal reason for speech or comprehension; representation and weight changes may interact.'),ensure_ascii=False,indent=2))
    end=res.query('scope=="strict32"')
    print(end.query('not correct').round(4).to_string(index=False))
    print(end.groupby('correct').nearest_boundary.agg(['size','median','min','max']).round(2))
    print(pd.DataFrame(frozen).round(4).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=OUT/'results')
    p.add_argument('--out',type=Path,default=OUT/'linear_natural_error_audit');a=p.parse_args();main(a.source,a.out)
