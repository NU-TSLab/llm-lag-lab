"""Evaluate every nonempty subset of the current five fixed features on 28/32 LOPO."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import warnings

from lopo32_evaluate import CORE, LABEL, OUT, PROB, TEXT, aggregate, labels, save
from lopo32_new_features import sha
from lopo_score_boundary_search import get_inputs
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

FEATURES=tuple([*TEXT,*CORE]); NAMES={'sentence_score':'文章難易度','vocabulary_score':'専門語彙難易度',
    'onset':'発声待ち時間','run_mean':'平均連続発話時間','ratio':'内部発話割合'}
SUBSETS=[ss for n in range(1,len(FEATURES)+1) for ss in combinations(FEATURES,n)]
REFERENCE={'text':tuple(TEXT),'audio':tuple(CORE),'early':FEATURES}


def group(subset):
    if all(k in TEXT for k in subset):return 'text'
    if all(k in CORE for k in subset):return 'audio'
    return 'early'


def evaluate(d,scores,ref):
    n_people=len(scores); expected_rows=n_people*6
    who=d.participant_id.unique(); cohort=d.iloc[::6].cohort.to_numpy()
    assert len(who)==n_people and len(d)==expected_rows
    y=labels(scores,[36.,56.]); position=np.arange(n_people)
    t=d[TEXT].to_numpy(float); a=d[CORE].to_numpy(float); b=d[[f'normal_{k}' for k in CORE]].to_numpy(float)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert set(y)=={0,1,2}
    rows=[]
    for i,pid in enumerate(who):
        tr=position!=i;tre=np.repeat(tr,6);te=~tre;yt=np.repeat(y[tr],6)
        assert tre.sum()==6*(n_people-1) and te.sum()==6 and set(yt)=={0,1,2}
        floor=np.maximum(.1*np.median(abs(b[tre]),axis=0),.001); av=(a-b)/(abs(b)+floor)
        for q in d.question_id.unique():
            eligible=(d.cohort.ne('added4')&d.question_id.eq(q)).to_numpy()
            av[eligible]-=np.median(av[eligible&tre],axis=0)
        allx=np.c_[t,av]
        for subset in SUBSETS:
            idx=[FEATURES.index(k) for k in subset]; x=allx[:,idx]; mode=group(subset)
            model=make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),
                LogisticRegression(C=.1,penalty='l2',class_weight='balanced',max_iter=3000,random_state=42))
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning);model.fit(x[tre],yt)
            assert np.array_equal(model.classes_,np.arange(3))
            p,_=aggregate(model.predict_proba(x[te])); assert np.isfinite(p).all() and np.isclose(p.sum(),1)
            if subset==REFERENCE[mode]:
                saved=ref.loc[(pid,mode)];assert LABEL[y[i]]==saved.truth
                np.testing.assert_allclose(p,saved[PROB].to_numpy(float),atol=1e-10,rtol=0)
            pr=int(p.argmax())
            rows.append(dict(n_people=n_people,features='+'.join(subset),features_ja='＋'.join(NAMES[k] for k in subset),
                n_features=len(subset),mode=mode,is_full_reference=subset==REFERENCE[mode],participant_id=pid,cohort=cohort[i],
                score=int(scores[i]),truth=LABEL[y[i]],prediction=LABEL[pr],correct=pr==y[i],**dict(zip(PROB,p))))
    assert len(rows)==n_people*31
    return pd.DataFrame(rows)


def summarize(pred):
    metrics=[]; matrices=[]
    for (size,mode,ss),z in pred.groupby(['n_people','mode','features'],sort=False):
        assert z.participant_id.is_unique and len(z)==size
        refs=pred[pred.n_people.eq(size)&pred['mode'].eq(mode)&pred.is_full_reference].set_index('participant_id').loc[z.participant_id]
        assert np.array_equal(z.truth.to_numpy(),refs.truth.to_numpy())
        change=z.correct.to_numpy(int)-refs.correct.to_numpy(int)
        common=dict(n_people=size,mode=mode,features=ss,features_ja=z.features_ja.iloc[0],n_features=z.n_features.iloc[0],
                    is_full_reference=bool(z.is_full_reference.iloc[0]))
        groups=[('all',np.ones(size,bool))] if size==28 else [('all',np.ones(size,bool)),('prior28',z.cohort.ne('added4').to_numpy()),('added4',z.cohort.eq('added4').to_numpy())]
        for subset,keep in groups:
            w=z.iloc[keep]; cm=confusion_matrix(w.truth,w.prediction,labels=LABEL);cnt=cm.sum(1);n=int(keep.sum());present=cnt>0
            r=np.divide(cm.diagonal(),cnt,out=np.full(3,np.nan),where=present)
            key=dict(**common,subset=subset)
            metrics.append(dict(**key,n=n,correct=int(cm.trace()),accuracy=cm.trace()/n,
                macro_f1=f1_score(w.truth,w.prediction,labels=LABEL[present],average='macro',zero_division=0),uar=float(np.nanmean(r)),
                n_low=cnt[0],n_mid=cnt[1],n_high=cnt[2],low_correct=cm[0,0],mid_correct=cm[1,1],high_correct=cm[2,2],
                gain_vs_full=int(sum(change[keep]>0)),loss_vs_full=int(sum(change[keep]<0))))
            for i,j in np.ndindex(3,3):
                matrices.append(dict(**key,truth=LABEL[i],prediction=LABEL[j],count=int(cm[i,j]),
                    row_fraction=cm[i,j]/cnt[i] if cnt[i] else np.nan))
    return pd.DataFrame(metrics),pd.DataFrame(matrices)


def run(source,out):
    watch={source/k:sha(source/k) for k in ['features_192_answers.csv','paper_item_matrix_anonymous.csv','participant_probabilities.csv']}
    d,s=get_inputs(source); known=pd.read_csv(source/'participant_probabilities.csv'); data=[]
    for n,scope in [(28,'legacy28'),(32,'fixed32')]:
        ref=known[known.scope.eq(scope)&known['mode'].isin(REFERENCE)].set_index(['participant_id','mode'],verify_integrity=True)
        data.append(evaluate(d.iloc[:n*6].reset_index(drop=True),s[:n],ref))
        print(f'{n}名：31組合せを完了。従来3条件の確率も再現。',flush=True)
    pred=pd.concat(data,ignore_index=True); metrics,cm=summarize(pred)
    assert metrics.query('subset=="all"').groupby('n_people').size().tolist()==[31,31] and all(sha(k)==v for k,v in watch.items())
    out.mkdir(parents=True,exist_ok=False)
    for name,z in [('subset_metrics',metrics),('participant_probabilities',pred),('confusion_matrices',cm)]:save(z,out/f'{name}.csv')
    (out/'protocol.json').write_text(json.dumps(dict(conditions='fixed uniform 4 per item; cuts 36,56',
        subsets=len(SUBSETS),counts_by_mode={m:sum(group(ss)==m for ss in SUBSETS) for m in REFERENCE},
        cohort_sizes=[28,32],features=NAMES,model='L2 logistic regression C=.1, class balanced; same fold preprocessing and confidence grouping as prior',
        selection='exploratory fixed subsets, no independent confirmation',fixed_baselines_reproduced=True,source_csvs_unchanged=True),ensure_ascii=False,indent=2))
    sel=metrics.query('subset=="all"')
    print(sel[['mode','features','n_people','correct','mid_correct','macro_f1']].pivot(index=['mode','features'],columns='n_people').round(4).to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=OUT/'results')
    p.add_argument('--out',type=Path,default=OUT/'all_feature_subsets');a=p.parse_args();run(a.source,a.out)
