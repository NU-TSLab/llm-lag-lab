"""Aggregate a prespecified prefix from a chunked robustness run, independent of outcomes."""
import argparse
from pathlib import Path
import json
import time

import repeat_scoring_feature_search as r
from repeat_scoring_feature_search import pd, np, write, s


def main(out,n,expected_baseline=True):
    manifest=pd.read_csv(out/'抽選した分割.csv')
    assert manifest.trial_id.is_unique
    wanted=set(manifest.trial_id.iloc[:n])
    cols=dict(truth=str,pred=str)
    files=sorted((out/'chunks').glob('*.csv'))
    good=[]
    for f in files:
        a=pd.read_csv(f,dtype=cols)
        g=a[a.trial_id.isin(wanted)]
        if len(g):good.append(g)
    if not good:raise RuntimeError('No completed planned splits.')
    df=pd.concat(good,ignore_index=True)
    missing=wanted-set(df.trial_id)
    if missing:raise RuntimeError(f'Missing {len(missing)} of the first {n} planned splits.')
    assert len(wanted)==n and df.groupby('trial_id').size().eq(len(s.METHODS)*len(s.MODS)*5).all()
    assert not df.duplicated(['trial_id','method','mode','stage']).any()
    if expected_baseline:
        with np.load(r.PAST,allow_pickle=False) as z:
            p=z['probabilities'];truth=z['truth'][z['test_people']]
            mods=z['families'].tolist()
            base=df[(df.stage=='基準')&(df.method=='uniform')]
            for row in base.itertuples():
                pp=p[row.trial_id-1,mods.index(row.mode)].argmax(-1)
                yy=truth[row.trial_id-1]
                assert row.pred==''.join(map(str,pp)) and row.truth==''.join(map(str,yy))
    targets=['分割別の正誤と選択.csv','反復のまとめ.csv','検証.json']
    assert not any((out/x).exists() for x in targets)
    write(out,targets[0],df.sort_values(['trial_id','method','mode','stage']))
    write(out,targets[1],r.detail(df))
    (out/targets[2]).write_text(json.dumps(dict(n_splits=n,planned_split_ids=n,predeclared_prefix=True,
        same_22_6_people_for_each_method=True,inner_cv=4,baseline_verified=expected_baseline,
        seconds_from_manifest=time.time()-(out/'抽選した分割.csv').stat().st_mtime,
        caution='A time-budgeted robustness subset of the pre-existing 20,000 participant splits; not independent new participants.'),
        ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=500)
    p.add_argument('--out',type=lambda x:Path(x).resolve(),default=r.OUT)
    a=p.parse_args();main(a.out,a.n)
