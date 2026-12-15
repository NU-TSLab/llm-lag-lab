"""Prepare a blinded content-grading kit; never generate scores or transcripts."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import cohen_kappa_score

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
W=ROOT/'compare_reslut/analysis_output/results'
KIT=HERE/'compare_reslut_採点準備'
SEED=20261215
JOIN=['id','condition','slot']
CORE=['onset','run_mean','ratio']


def source():
    paths=pd.read_csv(W/'音声ファイル対応_取扱注意.csv')
    data=pd.read_csv(W/'特徴_回答別.csv')
    full=paths.merge(data[JOIN+CORE],on=JOIN,validate='one_to_one')
    assert len(full)==196 and full.id.nunique()==14
    return full


def create():
    KIT.mkdir(mode=0o700)
    sh=source().sample(frac=1,random_state=SEED).reset_index(drop=True)
    sh.insert(0,'answer_id',[f'A{i:03d}' for i in range(1,len(sh)+1)])
    sh[['answer_id','source',*JOIN]].to_csv(KIT/'研究者用_対応表_採点者に渡さない.csv',mode='x',index=False,encoding='utf-8-sig')
    for i,letter in enumerate(('A','B'),1):
        sh[['answer_id','slot']].sample(frac=1,random_state=SEED+i).assign(
            transcript='',grade='',evidence='',unusable_reason='').to_csv(
                KIT/f'採点者{letter}_入力票.csv',mode='x',index=False,encoding='utf-8-sig')


def read_sheet(path,rater):
    s=pd.read_csv(path).set_index('answer_id',verify_integrity=True)
    s['grade']=pd.to_numeric(s.grade,errors='raise')
    assert s.grade.dropna().isin([0,1,2,3]).all()
    assert not (s.grade.isna()&s.unusable_reason.isna()).any(), 'Every unanswered grade needs an unusable reason.'
    return s.grade.rename(f'grade_{rater}')


def residual(vec,who,slot):
    # Common difficulty of the seven matched questions and the constant
    # differences between people are nuisance regressors on paired deltas.
    x=np.c_[pd.get_dummies(who,dtype=float),pd.get_dummies(slot,dtype=float)]
    v=rankdata(vec)
    return v-x@np.linalg.lstsq(x,v,rcond=None)[0]


def estimate(Z, f):
    a=residual(Z[f],Z.id,Z.slot)
    b=residual(Z['grade'],Z.id,Z.slot)
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den>1e-9 else np.nan


def process(file_a,file_b,dest):
    ids=pd.read_csv(KIT/'研究者用_対応表_採点者に渡さない.csv').set_index('answer_id',verify_integrity=True)
    aa=read_sheet(file_a,'A')
    bb=read_sheet(file_b,'B')
    assert set(aa.index)==set(bb.index)==set(ids.index)
    both=ids.join(aa).join(bb).reset_index().merge(source()[JOIN+CORE],on=JOIN,validate='one_to_one')
    valid=both.dropna(subset=['grade_A','grade_B']).copy()
    assert len(valid)>0
    k=cohen_kappa_score(valid.grade_A,valid.grade_B,labels=[0,1,2,3],weights='quadratic')
    valid['grade']=(valid.grade_A+valid.grade_B)/2
    paired=valid.pivot(index=['id','slot'],columns='condition',values=['grade',*CORE]).dropna()
    d=(paired.xs('easy',axis=1,level=1)-paired.xs('difficult',axis=1,level=1)).reset_index()
    grouped=[x for _,x in d.groupby('id',sort=True)]
    assert len(grouped)>=3
    rng=np.random.default_rng(SEED)
    boot=array=np.empty((2000,3))
    for j in range(len(array)):
        l=rng.integers(len(grouped),size=len(grouped))
        u=pd.concat([grouped[i].assign(id=f'new{h}') for h,i in enumerate(l)],ignore_index=True)
        array[j]=[estimate(u,f) for f in CORE]
    boot_s=np.nanquantile(boot,[.025,.975],axis=0)
    out=[dict(feature=f,paired_rank_rho=estimate(d,f),ci_low=boot_s[0,i],ci_high=boot_s[1,i],
              n_people=len(grouped),n_matched_items=len(d),n_double_scored=len(valid),rater_quadratic_kappa=k)
         for i,f in enumerate(CORE)]
    pd.DataFrame(out).to_csv(dest,mode='x',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    app=argparse.ArgumentParser()
    app.add_argument('--scores',nargs=3,type=Path,metavar=('RATER_A','RATER_B','OUT'))
    ns=app.parse_args()
    if ns.scores:
        assert HERE in ns.scores[2].resolve().parents
        process(*ns.scores)
    else:
        create()
