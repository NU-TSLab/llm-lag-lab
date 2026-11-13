"""Independent arithmetic checks of latest person-level correlation tables."""
from pathlib import Path
import sys,json
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,false_discovery_control
HERE=Path(__file__).resolve().parent;D=HERE/'validated_results'
def main():
    p=pd.read_csv(D/'participant_feature_values.csv');r=pd.read_csv(D/'correlations_all_groups.csv')
    assert len(p)==28*56 and not p[['participant_id','feature','form']].duplicated().any()
    for row in r.itertuples():
        g=p[(p.feature==row.feature)&(p.form==row.form)]
        if row.group!='all28':g=g[g.cohort==row.group]
        g=g.dropna(subset=['value','再採点点数'])
        assert len(g)==row.n
        if np.isfinite(row.rho):assert abs(spearmanr(g.value,g['再採点点数']).statistic-row.rho)<1e-12
        if np.isfinite(row.loo_min):
            values=[spearmanr(g.drop(index=i).value,g.drop(index=i)['再採点点数']).statistic for i in g.index]
            assert abs(min(values)-row.loo_min)<1e-12 and abs(max(values)-row.loo_max)<1e-12
    for group,g in r.groupby('group'):
        good=g.p_permutation.notna();assert np.allclose(false_discovery_control(g.loc[good,'p_permutation']),g.loc[good,'q_bh'])
    answer=pd.read_csv(D/'answer_features_168.csv');base=pd.read_csv(D/'baseline_features_28.csv').set_index('participant_id')
    floors=json.loads((D/'baseline_floors.json').read_text())
    for (feature,form),g in p.groupby(['feature','form']):
        vals=answer[feature].copy()
        if form=='relative':
            bv=answer.participant_id.map(base[feature]);vals=(vals-bv)/(bv.abs()+floors[feature])
        agg=pd.DataFrame({'id':answer.participant_id,'v':vals}).groupby('id').v.agg(['count','mean','median'])
        for row in g.itertuples():
            q=agg.loc[row.participant_id];assert q['count']==row.valid_answers
            if q['count']>=3:assert np.isclose(row.value,q['mean']) and np.isclose(row.median,q['median'])
            else:assert np.isnan(row.value)
    # Recompute weighted scores directly from formal correctness columns and assigned item points.
    score=pd.read_csv(HERE.parents[1]/'20261112/item_difficulty_weighting/再採点_全28名.csv')
    X=score[[f'問{j}_正誤' for j in range(1,26)]].to_numpy()
    w=1/((X.sum(axis=0)+1)/(len(X)+2));points=100*w/w.sum()
    assert np.allclose(X@points,score['再採点点数']) and np.isclose(points.sum(),100)
    obj=dict(person_feature_count=len(p),correlations_checked=len(r),aggregation_and_normalization_verified=True,
             scipy_BH_match=True,all_LOO_ranges_match=True,weighted_score_arithmetic_verified=True)
    with (D/'independent_checks.json').open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
    print('PASS',obj)
if __name__=='__main__':main()
