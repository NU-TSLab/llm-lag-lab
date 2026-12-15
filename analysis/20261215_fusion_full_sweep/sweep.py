"""Replay fixed predictions across 101 ratios and all continuous decision regions."""
from csv import DictReader
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('FUSION_SWEEP_OUT',str(HERE))).resolve()
assert OUT==HERE or HERE in OUT.parents
OLD=ROOT/'20261215_fusion_main_level_2/tables'
FIELDS=['p_low','p_mid','p_high']
TOL=F('0.0000000000001')
REFS=('reference_text','audio3','joint5','late_050','late_learned')

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(DictReader(f))

def data(n,replay,llm,previous):
    records=sorted([r for r in replay if r['condition']=='current' and int(r['cohort_size'])==n and r['model']=='audio3'],
                   key=lambda r:r['participant_id'])
    assert len(records)==n
    ids=[r['participant_id'] for r in records]
    votes={p:[int(llm[p,f'q{i}']['pred']) for i in range(1,7)] for p in ids}
    audio=[[F(r[k]) for k in FIELDS] for r in records]
    t=[[F(votes[p].count(i),6) for i in range(3)] for p in ids]
    slopes=[[a-b for a,b in zip(ar,tr)] for ar,tr in zip(audio,t)]
    y=np.array([int(r['truth']) for r in records])
    old=previous[previous.n_people.eq(n)].sort_values('participant_id')
    refs={}
    for k in REFS:
        m=old[old.model.eq(k)]
        assert m.participant_id.tolist()==ids and np.array_equal(m.truth,y)
        refs[k]=m.pred.to_numpy(int)
    return t,slopes,y,old,refs

def predict(start,slopes,w):
    chosen=[]
    for z,v in zip(start,slopes):
        scores=[a+w*b for a,b in zip(z,v)]
        high=max(scores)
        ranks=[k for k,s in enumerate(scores) if high-s<=TOL]
        chosen.append(ranks[0] if len(ranks)==1 else 1)
    return np.array(chosen)

def edges(start,slopes):
    limits={F(0),F(1)}
    for z,v in zip(start,slopes):
        for a,b in combinations(range(3),2):
            d=v[a]-v[b]
            if d:
                for gap in (-TOL,F(0),TOL):
                    w=(gap-(z[a]-z[b]))/d
                    if 0<w<1:limits.add(w)
    return sorted(limits)

def summary(y,p,refs):
    c=np.bincount(3*y+p,minlength=9).reshape(3,3)
    d=dict(correct=int(np.trace(c)),accuracy=(y==p).mean(),macro_f1=f1_score(y,p,labels=[0,1,2],average='macro',zero_division=0),
           **{f'{k}_correct':int(c[j,j]) for j,k in enumerate(['low','mid','high'])},
           **{f'{k}_predicted':int(c[:,j].sum()) for j,k in enumerate(['low','mid','high'])})
    for k,v in refs.items():
        ch=(p==y).astype(int)-(v==y).astype(int)
        d[f'delta_vs_{k}']=int(ch.sum())
        d[f'improved_vs_{k}']=int(sum(ch==1));d[f'worsened_vs_{k}']=int(sum(ch==-1))
    return d

def main():
    replay=read(ROOT/'20261214_person_level/tables/replay_people.csv')
    ans=read(OLD/'llm_answers.csv')
    llm={(r['participant_id'],r['question_id']):r for r in ans}
    assert len(ans)==len(llm)==192 and all(r['pred'] in '012' and r['parsed']=='True' for r in ans)
    prev=pd.read_csv(OLD/'original_predictions.csv').query('text_variant=="model_original"')
    ints=[]; all_cells=[]; ref_rows=[]
    for n in [28,32]:
        start,slopes,y,old,refs=data(n,replay,llm,prev)
        for k,p in refs.items():ref_rows.append(dict(n_people=n,model=k,**summary(y,p,refs)))
        for k in range(101):
            p=predict(start,slopes,F(k,100))
            if k%10==0:
                np.testing.assert_array_equal(p,old[old.model.eq(f'late_{k:03d}')].pred.to_numpy())
            ints.append(dict(n_people=n,audio_percent=k,text_percent=100-k,**summary(y,p,refs)))
        ed=edges(start,slopes)
        cells=[(w,w,'point') for w in ed]+[(lo,hi,'open_interval') for lo,hi in zip(ed,ed[1:])]
        for lo,hi,kind in sorted(cells):
            probe=(lo+hi)/2
            p=predict(start,slopes,probe)
            all_cells.append(dict(n_people=n,kind=kind,lower_audio_percent=float(100*lo),upper_audio_percent=float(100*hi),
                                  lower_audio_ratio_exact=str(lo),upper_audio_ratio_exact=str(hi),**summary(y,p,refs)))
    for name,rows in [('sweep_101.csv',ints),('all_decision_regions.csv',all_cells),('reference.csv',ref_rows)]:
        pd.DataFrame(rows).to_csv(OUT/name,mode='x',encoding='utf-8-sig',index=False)

if __name__=='__main__':main()
