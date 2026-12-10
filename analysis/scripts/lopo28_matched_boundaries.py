"""Redo 28-person LOPO using the same score, boundary and model conditions as the 32-person charts."""
import argparse
import json
import os
from pathlib import Path
from itertools import product

from lopo32_evaluate import LABEL, OUT, PROB, edges, fit_modes, labels, points, save
from lopo32_new_features import sha
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

SCOPE='strict28'; N=28
MODES=('text','audio','early'); SCORINGS=('uniform','inverse','linear')
BOUNDS=('natural','tertile')


def run(source,out):
    files=[source/f'{k}.csv' for k in ('features_192_answers','paper_item_matrix_anonymous','participant_probabilities')]
    before={p:sha(p) for p in files}
    features,paper,known=(pd.read_csv(p) for p in files)
    d=features[features.cohort.ne('added4')].sort_values(['participant_id','question_id']).reset_index(drop=True)
    count=d.groupby('participant_id').size()
    ids=count.index
    assert len(d)==N*6 and len(ids)==N and count.eq(6).all() and d.groupby('participant_id').question_id.nunique().eq(6).all()
    assert d.groupby('participant_id').cohort.first().value_counts().to_dict()=={'old20':20,'new8':8}
    x=paper.set_index('participant_id',verify_integrity=True).loc[ids,[f'Q{i}' for i in range(1,26)]].to_numpy(float)
    assert x.shape==(N,25) and np.isin(x,[0,1]).all()
    matches=known.query('scope=="legacy28" and mode in @MODES').set_index(['participant_id','mode'])
    assert len(matches)==N*len(MODES)
    pred=[];folds=[]
    for i,pid in enumerate(ids):
        test=np.arange(N)==i; train=~test
        for scoring,boundary in [*product(SCORINGS,BOUNDS),('uniform','fixed')]:
            w,_,_=points(x[train],scoring); scores=x@w
            boundary_points=edges(scores[train],boundary); y=labels(scores,boundary_points)
            assert set(y[train])=={0,1,2} and test.sum()==1 and train.sum()==27
            found,_=fit_modes(d,train,test,y)
            if boundary=='fixed':
                for m in MODES:
                    check=matches.loc[(pid,m)]
                    assert check.truth==LABEL[y[i]]
                    np.testing.assert_allclose(found[m][0],check[PROB].to_numpy(float),atol=1e-10,rtol=0)
                continue
            keys=dict(scope=SCOPE,scoring=scoring,boundary=boundary,participant_id=pid,
                      truth=LABEL[y[i]],score=scores[i],cohort=d.iloc[i*6].cohort)
            folds.append(dict(**keys,lower=boundary_points[0],upper=boundary_points[1],n_training=int(train.sum()),
                              **{f'point_q{j+1}':a for j,a in enumerate(w)}))
            for m in MODES:
                pp=found[m][0]; pr=LABEL[pp.argmax()]
                pred.append(dict(**keys,mode=m,prediction=pr,correct=pr==LABEL[y[i]],**dict(zip(PROB,pp))))

    pred=pd.DataFrame(pred); metrics=[]; matrices=[]
    keys=['scope','scoring','boundary','mode']
    for params,g in pred.groupby(keys,sort=False):
        k=dict(zip(keys,params),subset='all')
        assert g.participant_id.is_unique and len(g)==N and np.allclose(g[PROB].sum(axis=1),1)
        cm=confusion_matrix(g.truth,g.prediction,labels=LABEL);n=cm.sum(1)
        assert cm.sum()==N
        metrics.append(dict(**k,n=N,correct=int(cm.trace()),accuracy=cm.trace()/N,macro_f1=f1_score(g.truth,g.prediction,labels=LABEL,average='macro',zero_division=0),n_low=n[0],n_mid=n[1],n_high=n[2],mid_correct=int(cm[1,1])))
        for i,j in np.ndindex(3,3):
            matrices.append(dict(**k,truth=LABEL[i],prediction=LABEL[j],count=int(cm[i,j]),row_fraction=cm[i,j]/n[i] if n[i] else np.nan))
    assert len(metrics)==18 and len(matrices)==162 and len(folds)==168 and all(sha(p)==sig for p,sig in before.items())
    out.mkdir(parents=True,exist_ok=False)
    folder=out/'figures';folder.mkdir()
    os.environ['MPLCONFIGDIR']=str(out.resolve()/'.matplotlib')
    from lopo32_figures import confusion_figures
    confusion_figures(folder,pd.DataFrame(metrics),pd.DataFrame(matrices),scope=SCOPE,people_n=N)
    for k,values in [('metrics',metrics),('confusion_matrices',matrices),('participant_probabilities',pred),('fold_scoring',folds)]:
        save(values,out/f'{k}.csv')
    (out/'protocol.json').write_text(json.dumps(dict(participants=N,answers=len(d),included_groups=['old20','new8'],
        excluded_group='added4',train_n=N-1,folds=N,boundaries=list(BOUNDS),scorings=list(SCORINGS),modes=list(MODES),
        label_definition='Both item weighting and adaptive cutoffs fit on the 27 training people in each fold.',
        conventional_36_56_predictions_reproduced=True,source_files_unchanged=True),ensure_ascii=False,indent=2))
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=OUT/'results')
    p.add_argument('--out',type=Path,default=OUT/'matched_legacy28');a=p.parse_args();run(a.source,a.out)
