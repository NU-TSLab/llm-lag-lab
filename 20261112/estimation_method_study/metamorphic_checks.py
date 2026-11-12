"""Negative controls for leakage, set kernels, and training-only projection."""
from research import *
from methods import MethodStudy,class_from_score
from ssl_trial import SSLStudy
from sklearn.metrics.pairwise import rbf_kernel


def main():
    checks=[];start=time.monotonic()
    s=MethodStudy();tr=tuple(s.d.old);held=s.d.new
    original={}
    for method in ['lr_mean','bag_kernel','gp_score']:
        best,_=s.choose(tr,'fusion',method)
        original[method]=(best['config'],s.predict(tr,'fusion',method,best['config'])['p'].copy())
    altered=MethodStudy();altered.y[held]=2;altered.scores[held]=100.
    for method,(config,prob) in original.items():
        best,_=altered.choose(tr,'fusion',method)
        assert best['config']==config
        assert np.allclose(prob,altered.predict(tr,'fusion',method,config)['p'],atol=1e-10)
        checks.append(dict(test='heldout_labels_and_scores_changed',method=method,passed=True))
    s=MethodStudy();x=s.matrix(tr,'fusion');query=int(s.d.new[0]);others=s.d.rows(s.d.new[1:])
    t=MethodStudy();t.d.text[others]=99999.
    changed=t.matrix(tr,'fusion')
    assert np.allclose(x[list(tr)],changed[list(tr)],atol=1e-10)
    assert np.allclose(x[query],changed[query],atol=1e-10)
    checks.append(dict(test='other_new_people_text_cannot_change_train_or_query_scaling',passed=True))
    s=SSLStudy();before=s.matrix(tr,'text_wavlm_diff3')
    t=SSLStudy();t.means['diff'][t.d.new[1:]]=1e6
    after=t.matrix(tr,'text_wavlm_diff3')
    assert np.allclose(before[list(tr)],after[list(tr)],atol=1e-9) and np.allclose(before[query],after[query],atol=1e-9)
    checks.append(dict(test='other_new_people_embeddings_cannot_change_train_or_query_PCA',passed=True))
    s=MethodStudy();bag=s.bag(tr,'fusion');rng=np.random.default_rng(2026111211)
    shuffled=np.array([b[rng.permutation(6)] for b in bag]);p=bag.shape[-1]
    k0=rbf_kernel(bag.reshape(168,p),gamma=.5/p).reshape(28,6,28,6).mean((1,3))
    k1=rbf_kernel(shuffled.reshape(168,p),gamma=.5/p).reshape(28,6,28,6).mean((1,3))
    assert np.allclose(k0,k1,atol=1e-10)
    assert np.linalg.eigvalsh(k0).min()>-1e-8
    checks.append(dict(test='bag_kernel_permutation_invariant_and_PSD',passed=True))
    assert class_from_score([35.9,36.,55.9,56.]).tolist()==[0,1,1,2]
    checks.append(dict(test='original_score_boundaries_exact',passed=True))
    f=pd.read_csv(OUT/'main/metrics.csv')
    expected={'old20_LOPO':{'text':9,'audio':17,'fusion':17},
              'all28_LOPO':{'text':14,'audio':22,'fusion':23},
              'old20_to_new8':{'text':6,'audio':3,'fusion':4}}
    for scope,items in expected.items():
        for family,count in items.items():
            assert int(f[(f.scope==scope)&(f.family==family)&(f.method=='legacy_answer_lr')].correct.iloc[0])==count
    checks.append(dict(test='all_legacy_reference_counts_reproduced',passed=True))
    for name in ['main','semantic','ssl']:
        f=pd.read_csv(OUT/f'{name}/choices.csv')
        assert all(not(set(r.train_people.split(';'))&set(r.test_people.split(';'))) for r in f.itertuples())
    checks.append(dict(test='saved_subject_splits_disjoint',passed=True))
    json_new('verification/metamorphic_tests.json',dict(checks=checks,seconds=time.monotonic()-start,
        purpose='Implementation leakage checks only, not independent generalization evidence'))
    print('Metamorphic checks passed',len(checks),round(time.monotonic()-start,1),'seconds',flush=True)


if __name__=='__main__':main()
