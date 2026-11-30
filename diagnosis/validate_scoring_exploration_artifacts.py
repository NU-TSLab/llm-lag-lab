"""Check every reported repeated prediction against the archived split assignments."""
import json

import search_score_features_classifiers as s
import repeat_scoring_feature_search as r
from search_score_features_classifiers import np,pd

REP=s.HERE/'scoring_feature_classifier_repeated_verified'
OUT=s.DIR/'最終整合性チェック.json'


def verify():
    m=pd.read_csv(REP/'抽選した分割.csv').set_index('trial_id')
    spec=pd.read_csv(REP/'分割別の正誤と選択.csv',dtype={'truth':str,'pred':str});got=spec.trial_id.unique()
    n=len(got)
    assert set(got)==set(m.index[:n]) and m.index.is_unique
    assert len(spec)==n*7*3*5 and not spec.duplicated(['trial_id','method','mode','stage']).any()
    assert spec.groupby(['trial_id','method']).truth.nunique().eq(1).all()
    assert spec.truth.str.len().eq(6).all() and spec.pred.str.len().eq(6).all()
    assert all(sum(x==y for x,y in zip(a,b))==v for a,b,v in zip(spec.truth,spec.pred,spec.correct))
    q=spec[(spec.method=='uniform')&(spec.stage=='基準')]
    with np.load(r.PAST,allow_pickle=False) as z:
        truth=z['truth'][z['test_people']];pred=z['probabilities'];modes=z['families'].tolist()
        for k,v in m.iterrows():
            train=np.array(v.train_indices.split(';'),int);test=np.array(v.test_indices.split(';'),int)
            assert not np.intersect1d(train,test).size and len(set(train))==22 and len(set(test))==6
            assert np.array_equal(train,z['train_people'][k-1]) and np.array_equal(test,z['test_people'][k-1])
        names=np.array(modes)
        for row in q.itertuples():
            expected=pred[row.trial_id-1,np.flatnonzero(names==row.mode)[0]].argmax(-1)
            assert np.array_equal(expected,np.array(list(row.pred),int))
            assert truth[row.trial_id-1].tolist()==list(map(int,row.truth))
    t=pd.read_csv(s.DIR/'LOPO_選定結果.csv').query('scope=="LOPO"')
    assert t.n.eq(28).all()
    for row in t.itertuples():
        c=np.array(json.loads(row.cm));assert c.sum()==28 and c.trace()==row.correct
        assert c[1,1]==row.middle_correct and c[1].sum()==row.middle_total
    v=pd.read_csv(s.HERE/'scoring_targeted_spectral_repeat/候補絞り込み_分割別.csv')
    g=pd.read_csv(s.HERE/'scoring_gaussian_classifier_repeat_verified/ガウス分類器_分割別予測.csv')
    for key in ['uniform','linear']:
        for gmode,vstage in [('fusion','基準LR'),('flux-fusion','補正前を固定')]:
            aa=g[(g.method==key)&(g.input==gmode)&(g.classifier=='従来LR')].set_index('trial').sort_index()
            bb=v[(v.method==key)&(v.stage==vstage)].set_index('trial').sort_index()
            assert len(aa)==1000 and aa.correct.equals(bb.correct) and aa.mid_correct.equals(bb.mid_hit)
    summary=dict(broad_repeat_n=n,rows_all_scoring_methods_checked=len(spec),same_test_order_as_historical_splits=True,
                 reproduced_archived_uniform_accuracy_trials=len(q),verified_28_person_confusion_matrices=len(t),
                 independent_code_agreement_on_gaussian_test_anchors='4 x 1,000 matched split-level overall and middle-class counts',
                 evaluation_participants_do_not_overlap_training=True,uses_distinct_people_per_fold=True)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if OUT.exists():raise FileExistsError(OUT)
    OUT.write_text(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':verify()
