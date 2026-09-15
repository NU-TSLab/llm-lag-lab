#!/usr/bin/env python3
"""Exploratory fixed-condition landscape; not an unbiased final estimate."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import run_bounded_exhaustive_search as s


def main():
    d=s.load_data(); out=s.OUT; subsets=[z for k in range(1,5) for z in __import__('itertools').combinations(range(4),k)]
    cores=[(z,r,q) for z in subsets for r in s.REPRESENTATIONS for q in s.QUESTION]
    prob={c:np.zeros((len(d),3)) for c in cores}
    for no,pid in enumerate(sorted(d.participant_id.unique()),1):
        tr=d[d.participant_id.ne(pid)];te=d[d.participant_id.eq(pid)]
        for c in cores:prob[c][te.index]=s.fit_candidate(tr,te,*c)
        print(f'[fixed landscape {no:02d}/20] {pid}',flush=True)
    rows=[]
    for c,p in prob.items():
      for agg in s.AGGREGATORS:
        _,y,pp=s.participant_probs(d,p,agg);m=s.metrics(y,pp)
        rows.append({'candidate':s.candidate_name(*c,agg),'features':';'.join(s.AUDIO[i] for i in c[0]),'feature_count':len(c[0]),'representation':c[1],'question_correction':c[2],'aggregator':agg,**{k:v for k,v in m.items() if k!='confusion_matrix'},'middle_recall':m['confusion_matrix'][1][1]/6,'confusion_matrix':json.dumps(m['confusion_matrix'])})
    z=pd.DataFrame(rows).sort_values(['macro_f1','middle_recall','balanced_accuracy','accuracy','feature_count'],ascending=[False,False,False,False,True])
    z.to_csv(out/'exploratory_fixed_candidate_landscape.csv',index=False,encoding='utf-8-sig')
    b=z.iloc[0]
    md=f'''# 固定条件の探索的比較（候補発見用）

## 最良の固定候補

- 特徴: {b.features}
- 話者相対化: {b.representation}
- 質問補正: {b.question_correction}
- 6回答集約: {b.aggregator}
- Accuracy: {b.accuracy:.1%}（{int(b.correct)}/20）
- Macro-F1: {b.macro_f1:.3f}
- 中Recall: {b.middle_recall:.1%}

## 重要な注意

この表は1,200条件の外側LOPO結果を比較して、その中から最高値を選んだ探索的結果である。したがって最高値には選択バイアスがあり、最終性能として報告できない。研究上は特徴候補を固定するために使用し、最終評価は新規参加者で行う。Nested LOPOで条件選択自体を内側に入れた結果は `綿密探索_結果と考察.md` を参照する。
'''
    (out/'固定条件探索_候補発見結果.md').write_text(md,encoding='utf-8')
    print(z.head(15).to_string(index=False))


if __name__=='__main__':main()
