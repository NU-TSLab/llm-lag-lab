"""Descriptive summaries of the fixed 32-person exhaustive results."""
from argparse import ArgumentParser
from pathlib import Path
from math import comb

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def write(df,out,name):
    df.to_csv(out/name,mode='x',index=False,encoding='utf-8-sig')


def main(results):
    assert results.resolve().parent==HERE
    out=results/'詳細集計'
    out.mkdir(mode=0o700)
    d=pd.read_csv(results/'lopo32_全組合せ精度.csv')
    base=d.loc[d.subset_id=='audio3'].iloc[0]
    c=d.loc[d.kind=='candidate'].copy()
    sets={frozenset(row.features.split('+')):row for row in c.itertuples()}
    assert len(sets)==1023
    size=[]
    for k,g in c.groupby('n_features'):
        assert len(g)==comb(10,k)
        best=g.sort_values('rank_exploratory').iloc[0]
        size.append(dict(n_features=k,n_combinations=len(g),worst_correct=g.correct.min(),
                         median_correct=g.correct.median(),best_correct=g.correct.max(),
                         best_mid_correct=best.mid_correct,best_macro_f1=best.macro_f1,
                         best_id=best.subset_id,best_features=best.features_ja,
                         maximum_middle_correct=g.mid_correct.max()))
    by_size=pd.DataFrame(size)
    write(by_size,out,'特徴数別の成績.csv')
    fs=pd.read_csv(results/'探索対象_別収録上位10特徴.csv')
    attr=[]
    for f,label in zip(fs.feature,fs.label):
        sub=c.features.str.split('+').map(lambda v:f in v)
        change=[]
        mid=[]
        for s,row in sets.items():
            if f not in s:
                stronger=sets[s|{f}]
                change.append(int(stronger.correct-row.correct))
                mid.append(int(stronger.mid_correct-row.mid_correct))
        assert len(change)==511
        attr.append(dict(feature=f,label=label,n_matched_models=len(change),
                         single_correct=sets[frozenset([f])].correct,single_mid_correct=sets[frozenset([f])].mid_correct,
                         best_with=c.loc[sub,'correct'].max(),best_without=c.loc[~sub,'correct'].max(),
                         appears_in_top=int((sub&(c.correct==c.correct.max())).sum()),
                         appears_in_top_within_one=int((sub&(c.correct>=c.correct.max()-1)).sum()),
                         median_added_correct=np.median(change),mean_added_correct=np.mean(change),
                         improved_if_added=sum(x>0 for x in change),same_if_added=sum(x==0 for x in change),
                         worse_if_added=sum(x<0 for x in change),mean_added_middle_correct=np.mean(mid)))
    effects=pd.DataFrame(attr)
    write(effects,out,'残りの特徴を固定して1つ加えた場合.csv')
    write(c.loc[c.correct==c.correct.max()],out,'全体同率首位.csv')
    write(c.loc[c.mid_correct==c.mid_correct.max()].sort_values('rank_exploratory'),out,'中理解度同率首位.csv')
    print(by_size.to_string(index=False))
    print(effects[['feature','single_correct','best_with','best_without','appears_in_top',
                   'mean_added_correct','improved_if_added','worse_if_added']].round(3).to_string(index=False))
    print('Frequency of correct counts',c.correct.value_counts().sort_index().to_dict())
    print('Audio3 versus candidate results, lower/equal/higher:',
          int(sum(c.correct<base.correct)),int(sum(c.correct==base.correct)),int(sum(c.correct>base.correct)))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('results',nargs='?',type=Path,default=HERE/'results32')
    main(parser.parse_args().results)
