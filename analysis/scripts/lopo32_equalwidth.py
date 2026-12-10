"""32-person LOPO using fixed [34, 67] cutoffs; keep all original results unchanged."""
import argparse
from pathlib import Path
import json
import os

from lopo32_evaluate import CORE, LABEL, OUT, PROB, ROOT, fit_modes, labels, points, save
from lopo32_new_features import sha
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

DESIGN=dict(scope='strict32',boundary='equalwidth')
SCORE=('uniform','inverse','linear')
MODES=('text','audio','early')
EDGES=np.array([34.,67.])


def run(source,out):
    acoustic=source/'features_192_answers.csv'; paper=source/'paper_item_matrix_anonymous.csv'
    protected={p:sha(p) for p in (acoustic,paper,ROOT/'テスト採点.xlsx')}
    d=pd.read_csv(acoustic).sort_values(['participant_id','question_id']).reset_index(drop=True)
    xdf=pd.read_csv(paper).sort_values('participant_id').set_index('participant_id',verify_integrity=True)
    assert list(xdf.columns)==[f'Q{i}' for i in range(1,26)]
    x=xdf.to_numpy(float);ids=xdf.index.tolist()
    assert x.shape==(32,25) and np.isin(x,[0,1]).all()
    assert d.participant_id.unique().tolist()==ids and len(d)==192 and d.groupby('participant_id').question_id.nunique().eq(6).all()
    assert d.groupby('participant_id').size().eq(6).all() and d.iloc[::6].cohort.eq('added4').sum()==4
    assert labels(np.array([33.,34.,66.,67.]),EDGES).tolist()==[0,1,1,2]

    records=[]; folds=[]; references=[]
    for scoring in SCORE:
        ww,_,_=points(x,scoring);score_all=x@ww
        references.extend(dict(scoring=scoring,participant_id=pid,score=s,truth=LABEL[y])
                          for pid,s,y in zip(ids,score_all,labels(score_all,EDGES)))
        for i,pid in enumerate(ids):
            test=np.arange(32)==i;train=~test
            ww,_,_=points(x[train],scoring); score=x@ww; y=labels(score,EDGES)
            num=np.bincount(y[train],minlength=3)
            folds.append(dict(**DESIGN,scoring=scoring,participant_id=pid,low_train=num[0],mid_train=num[1],high_train=num[2],
                truth=LABEL[y[i]],test_score=score[i],**{f'point_q{j+1}':w for j,w in enumerate(ww)}))
            # The earlier LOPO implementation inserts 0 for any class absent from training.
            fitted,_=fit_modes(d,train,test,y)
            for mode in MODES:
                p=fitted[mode][0];assert np.allclose(p.sum(),1) and (num[y[i]] or p[y[i]]==0)
                pr=LABEL[int(p.argmax())]
                records.append(dict(**DESIGN,scoring=scoring,mode=mode,participant_id=pid,cohort=d.iloc[i*6].cohort,
                                    truth=LABEL[y[i]],prediction=pr,correct=pr==LABEL[y[i]],score=score[i],**dict(zip(PROB,p))))
    df=pd.DataFrame(records); f=pd.DataFrame(folds); metrics=[];matrices=[]
    for (scoring,mode),g in df.groupby(['scoring','mode'],sort=False):
        for subset,s in [('all',g),('prior28',g[g.cohort.ne('added4')]),('added4',g[g.cohort.eq('added4')])]:
            cm=confusion_matrix(s.truth,s.prediction,labels=LABEL); count=cm.sum(1); present=count>0
            keys=dict(**DESIGN,scoring=scoring,mode=mode,subset=subset)
            metrics.append(dict(**keys,n=len(s),correct=int(cm.trace()),accuracy=cm.trace()/len(s),
                macro_f1=f1_score(s.truth,s.prediction,labels=LABEL[present],average='macro',zero_division=0),
                n_low=count[0],n_mid=count[1],n_high=count[2],mid_correct=cm[1,1],
                missing_high_train=int(f.query('scoring==@scoring and high_train==0').participant_id.isin(s.participant_id).sum())))
            for i,j in np.ndindex(3,3):matrices.append(dict(**keys,truth=LABEL[i],prediction=LABEL[j],count=int(cm[i,j]),
                    row_fraction=cm[i,j]/count[i] if count[i] else np.nan))
    mm=pd.DataFrame(metrics); cm=pd.DataFrame(matrices)
    assert all(sha(p)==s for p,s in protected.items())
    out.mkdir(parents=True,exist_ok=False); os.environ['MPLCONFIGDIR']=str(out.resolve()/'.matplotlib')
    for name,data in [('metrics',mm),('confusion_matrices',cm),('participant_probabilities',df),
                      ('fold_scoring',f),('descriptive_full32_labels',references)]:save(data,out/f'{name}.csv')
    (out/'protocol.json').write_text(json.dumps(dict(n=32,answers=192,score_source=str(paper.relative_to(ROOT)),cutoffs=[34,67],
        thresholds='low <34; middle >=34 and <67; high >=67; apply to unrounded score (numerical precision rounded to 10 decimals)',
        model='Same frozen text/audio/early fusion LOPO pipeline; probability fusion not pictured.',
        weighted_score='Weights from training 31 only. If a class is absent from training, its predicted probability is zero.'),ensure_ascii=False,indent=2))
    from lopo32_figures import confusion_figures
    confusion_figures(out,mm,cm,{'equalwidth':'点数の幅を3分割'},
                      '低：34点未満 ／ 中：34点以上67点未満 ／ 高：67点以上。配点と分類器は学習31名から決定。',
                      '横：予測クラス　縦：筆記の正解クラス　｜　数字は人数、色は正解クラス内の比率')
    print(mm.query('subset=="all"').to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=OUT/'results')
    p.add_argument('--out',type=Path,default=OUT/'equalwidth_33_66');a=p.parse_args();run(a.source,a.out)
