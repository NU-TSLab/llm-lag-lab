"""Paired stability of specifically motivated features; no trial-wise feature selection."""
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from pathlib import Path

import search_score_features_classifiers as s
from search_score_features_classifiers import np,pd,sha,write,METHODS,EDGES

DIR=s.HERE/'scoring_repeated_feature_diagnostics'
SPLITS=s.HERE/'scoring_feature_classifier_repeated_verified/抽選した分割.csv'
FEATURES=(
    '長いポーズ後2秒の活動割合（補正前）',
    '連続発話時間中央値（補正前）',
    '活動区間のスペクトル変化量（補正前）',
    '活動区間のスペクトル変化量（基準補正）',
    '内部発話割合（補正前）',
    '参考回答との類似度',
    '重要概念の被覆率',
    '無回答表現',
)


def calculate(batch):
    d=s.STUDY.d
    indices=[s.STUDY.names.index(f) for f in FEATURES]
    outcomes=[]
    for trial,tr,te in batch:
        s.STUDY.fold_sources.clear()
        mat,per,pair,targets=s.STUDY.prepared(tr)
        assert not set(tr)&set(te)
        q=d.rows(tr);t=np.concatenate([d.person_rows[i] for i in te]);grp=d.who[q]
        for method,score in targets.items():
            lab=np.searchsorted(EDGES,np.round(score,10),side='right');y=lab[grp]
            cs=np.bincount(y,minlength=3);pm=np.flatnonzero(cs)
            sw=len(y)/(len(pm)*cs[y])
            for mode in ('text','audio','fusion'):
                base=s.STUDY.cols[mode]
                for j in [-1]+[k for k in indices if k in s.STUDY.ext[mode]]:
                    cols=tuple(sorted(base+([j] if j>=0 else [])))
                    z=s.classify('LR',.1,mat[q][:,cols],mat[t][:,cols],y,score[grp],sw,pm,cs)[0].argmax(-1)
                    ttruth=lab[te]
                    outcomes.append(dict(trial=int(trial),method=method,mode=mode,
                                         added='追加なし' if j<0 else s.STUDY.names[j],
                                         correct=int((z==ttruth).sum()),mid_hit=int(((z==1)&(ttruth==1)).sum()),
                                         mid_n=int((ttruth==1).sum())))
    return outcomes


def main(out,workers):
    start=time.monotonic()
    if out.exists():raise FileExistsError(out)
    refs={p:sha(p) for p in [*s.INPUTS,SPLITS]}
    data=pd.read_csv(SPLITS)
    rows=[(r.trial_id,[int(i) for i in r.train_indices.split(';')],[int(i) for i in r.test_indices.split(';')]) for r in data.itertuples()]
    assert len(rows)==len({tuple(te) for _,_,te in rows})==1000
    out.mkdir()
    jobs=[rows[i:i+20] for i in range(0,len(rows),20)]; result=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=s.init,initargs=((('LR',.1),),list(METHODS)),
                             mp_context=get_context('spawn')) as pool:
        todo=[pool.submit(calculate,z) for z in jobs]
        for f in as_completed(todo):result.extend(f.result())
    df=pd.DataFrame(result)
    summary=[]
    for (method,mode),g in df.groupby(['method','mode']):
        old=g[g.added.eq('追加なし')].set_index('trial')
        for name,q in g.groupby('added'):
            q=q.set_index('trial').loc[old.index]
            delta=q.correct-old.correct
            summary.append(dict(method=method,mode=mode,feature=name,n_splits=len(q),
                                accuracy=q.correct.mean()/6,baseline_accuracy=old.correct.mean()/6,
                                accuracy_delta=delta.mean()/6,mid_recall=q.mid_hit.sum()/q.mid_n.sum(),
                                baseline_mid_recall=old.mid_hit.sum()/old.mid_n.sum(),better=int((delta>0).sum()),tie=int((delta==0).sum()),
                                worse=int((delta<0).sum())))
    write(out,'固定追加_分割別.csv',df)
    write(out,'固定追加_反復の結果.csv',summary)
    assert all(sha(p)==h for p,h in refs.items())
    (out/'検証.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,n_splits=len(rows),
        features=FEATURES,caveat='Same cohort previously used to find promising features; not independent validation'),
        ensure_ascii=False,indent=2))
    print('fixed feature repeated controls complete',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    p=s.argparse.ArgumentParser();p.add_argument('--out',type=lambda x:Path(x).resolve(),default=DIR)
    p.add_argument('--workers',type=int,default=4);a=p.parse_args();main(a.out,a.workers)
