"""Sweep participant-level late-fusion weights on the stored LOPO probabilities."""
import argparse
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

BASE=Path(__file__).resolve().parents[2]/'analysis/20261210_lopo32'
KEYS=['scope','scoring','boundary']
LABELS=np.array(['低','中','高'])
PROBS=['p_low','p_mid','p_high']


def sha(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def run(source,out):
    before=sha(source)
    df=pd.read_csv(source)
    rows=[];summary=[];matrices=[]
    for key,g in df.groupby(KEYS,sort=False):
        names=dict(zip(KEYS,key))
        modes={m:g[g['mode'].eq(m)].set_index('participant_id',verify_integrity=True).sort_index()
               for m in ['text','audio','late']}
        t,a,l=(modes[m] for m in ['text','audio','late'])
        assert t.index.equals(a.index) and t.index.equals(l.index)
        assert t[['truth','cohort']].equals(a[['truth','cohort']]) and t[['truth','cohort']].equals(l[['truth','cohort']])
        tp,ap,lp=[z[PROBS].to_numpy() for z in (t,a,l)]
        for p in (tp,ap,lp):assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
        y=t.truth.to_numpy();tc=t.prediction.eq(t.truth).to_numpy();ac=a.prediction.eq(a.truth).to_numpy()
        for text_pct in range(0,101,10):
            w=text_pct/100
            p=w*tp+(1-w)*ap
            predicted=LABELS[p.argmax(1)];correct=predicted==y
            if text_pct in (0,50,100):
                z={0:a,50:l,100:t}[text_pct]
                np.testing.assert_allclose(p,z[PROBS],rtol=0,atol=1e-14)
                np.testing.assert_array_equal(predicted,z.prediction.to_numpy())
            spec=dict(**names,text_pct=text_pct,audio_pct=100-text_pct)
            for i,pid in enumerate(t.index):
                rows.append(dict(**spec,participant_id=pid,cohort=t.cohort.iloc[i],truth=y[i],
                    prediction=predicted[i],correct=bool(correct[i]),**dict(zip(PROBS,p[i]))))
            subgroups=[('all',np.ones(len(t),bool))]
            if t.cohort.eq('added4').any():
                subgroups.extend([('prior28',t.cohort.ne('added4').to_numpy()),('added4',t.cohort.eq('added4').to_numpy())])
            for sub,inc in subgroups:
                n=int(inc.sum());cm=confusion_matrix(y[inc],predicted[inc],labels=LABELS);totals=cm.sum(1)
                recall=np.divide(cm.diagonal(),totals,out=np.full(3,np.nan),where=totals>0)
                sm=dict(**spec,subset=sub,n=n,correct=int(cm.trace()),accuracy=float(cm.trace()/n),
                        macro_f1=float(f1_score(y[inc],predicted[inc],labels=LABELS[totals>0],average='macro',zero_division=0)),
                        uar=float(np.nanmean(recall)),
                        low_correct=int(cm[0,0]),low_n=int(totals[0]),mid_correct=int(cm[1,1]),mid_n=int(totals[1]),high_correct=int(cm[2,2]),high_n=int(totals[2]),
                        gain_vs_text=int(sum(inc&~tc&correct)),loss_vs_text=int(sum(inc&tc&~correct)),
                        gain_vs_audio=int(sum(inc&~ac&correct)),loss_vs_audio=int(sum(inc&ac&~correct)))
                summary.append(sm)
                for i,j in np.ndindex(3,3):matrices.append(dict(**spec,subset=sub,truth=LABELS[i],prediction=LABELS[j],count=int(cm[i,j])))
    assert before==sha(source)
    metrics=pd.DataFrame(summary)
    assert len(metrics.query('scope=="strict32" and subset=="all"'))==66
    out.mkdir(parents=True,exist_ok=False)
    for name,data in [('metrics',metrics),('participant_probabilities',rows),('confusion_matrices',matrices)]:
        pd.DataFrame(data).to_csv(out/f'{name}.csv',index=False,encoding='utf-8-sig')
    primary=metrics.query('scope=="strict32" and subset=="all"')
    print(primary.pivot(index=['text_pct','audio_pct'],columns=['boundary','scoring'],values='correct').to_string())
    print(primary.sort_values(['correct','macro_f1','uar'],ascending=False).head(12).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,default=BASE/'results/participant_probabilities.csv')
    parser.add_argument('--out',type=Path,default=BASE/'fusion_weight_sweep');a=parser.parse_args();run(a.source,a.out)
