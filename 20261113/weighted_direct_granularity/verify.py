"""Check direct labels/probabilities and refit selected person-disjoint partitions."""
from validate import *
import ast,re


def main():
    checks=[];fits=0
    old=np.load(ROOT/'20261112/repeated_holdout22_6/predictions_and_models.npz');ref_test=old['test_people'];ref_train=old['train_people']
    scores_table=pd.read_csv(SRC/'再採点_全28名.csv');paper=pd.read_csv(SRC/'正誤行列_匿名.csv').set_index('participant_id')
    for scope in ['LOPO28','holdout22_6']:
        initialize(scope);archive=np.load(OUT/f'{scope}_direct_predictions.npz');z={name:archive[name] for name in archive.files};prob=z['probabilities'];te=z['test_people'];d=G['d']
        assert np.allclose(prob.sum(-1),1) and np.isfinite(prob).all() and (prob>=0).all()
        assert list(z['person_ids'])==d.ids==scores_table.participant_id.tolist()
        source=np.load(SRC/f'{scope}_predictions_ratio_final.npz');source_p=source['probabilities'][:,[1,2]]
        assert np.allclose(prob[:,:,0,:,:,:3],source_p)
        for ki,k in enumerate([3,4,5]):
            assert np.all(prob[:,:,ki,:,: ,k:]==0)
            for s in range(2):
                actual=np.searchsorted(EDGES[k],G['scores'][:,s],side='right')
                assert np.array_equal(actual,z['all_labels'][:,s,ki])
                assert np.array_equal(np.take_along_axis(actual,te,axis=1),z['truth'][:,s,ki])
        if scope=='holdout22_6':
            assert np.array_equal(te,ref_test) and np.array_equal(G['train'],ref_train)
            assert len(te)==len(set(tuple(t) for t in te))==20000;selected=np.linspace(0,19999,20,dtype=int)
        else:selected=np.arange(28)
        for b in selected:
            tr=tuple(G['train'][b]);assert not set(tr)&set(te[b])
            X=paper.loc[d.ids,[f'item{j}' for j in range(1,26)]].to_numpy(int)
            c=X[list(tr)].sum(0);w=1/((c+1)/(len(tr)+2));points=100*w/w.sum();score=X@points
            assert np.allclose(score,G['scores'][b,1])
            changed=X.copy();changed[te[b]]=1-changed[te[b]];cc=changed[list(tr)].sum(0)
            assert np.array_equal(c,cc)
            trrows=d.rows(tr);terows=np.concatenate([d.person_rows[i] for i in te[b]]);j=G['ratio_index']
            tx=d.matrix(tr,'text');au=d.matrix(tr,'audio');fu=d.matrix(tr,'fusion');mats=[tx,au,fu,au[:,[j]],np.c_[tx,au[:,[j]]]]
            for s in range(2):
                for ki,k in enumerate([3,4,5]):
                    y=np.searchsorted(EDGES[k],G['scores'][b,s],side='right')
                    assert np.array_equal(np.bincount(y[list(tr)],minlength=k),z['training_support'][b,s,ki,:k])
                    for f,mat in enumerate(mats):
                        raw,classes,nit,ok=fit_predict(mat,trrows,terows,y);assert ok
                        p=np.zeros((len(terows),k));p[:,classes]=raw;actual=aggregate(p,len(te[b]),k)
                        assert np.allclose(actual,prob[b,s,ki,f,:,:k],atol=1e-10);fits+=1
            d.matrices.clear()
        checks.append(dict(scope=scope,folds=len(te),refit_checked_folds=len(selected)))
    for r in pd.read_csv(OUT/'source_hashes.csv').itertuples():assert sha(r.path)==r.sha256
    protected=pd.read_csv(ROOT/'20261112/hierarchical_class_granularity/protected_before.csv')
    assert all(sha(r.path)==r.sha256 for r in protected.itertuples())
    for p in OUT.glob('*.py'):ast.parse(p.read_text())
    report=(OUT/'再採点後_直接4分類5分類_検証報告.md').read_text()
    for link in re.findall(r'\]\(([^)]+)\)',report):
        if not link.startswith('http'):assert (OUT/link).is_file(),link
    assert len(list((OUT/'figures').glob('*')))==18
    m=pd.read_csv(OUT/'metrics.csv')
    for r in m.itertuples():
        cm=np.array(json.loads(r.cm));assert cm.shape==(r.k,r.k) and cm.sum()==r.repeated_test_events and cm.trace()==r.correct
        assert np.isclose(cm.trace()/cm.sum(),r.accuracy)
    jsonnew('verification_final.json',dict(scopes=checks,refitted_models=fits,all_refit_probabilities_match=True,
        direct_k_class_no_remapping=True,k3_reproduced=True,ratio_only_inputs_verified=True,
        strict_score_labels_recomputed_from_training_responses=True,strict_weights_invariant_to_test_responses=True,
        same_random20000_splits=True,unique_people=28,protected_files_unchanged=len(protected),all_sources_unchanged=True,
        all_metrics_and_report_links_valid=True))
    manifest=[dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=sha(p)) for p in OUT.rglob('*') if p.is_file() and 'runtime_cache' not in p.parts]
    csvnew('artifact_manifest.csv',manifest)
    print('PASS:',fits,'refits; direct targets, previous3-class reproduction, score isolation, outputs and protected sources verified.')


if __name__=='__main__':main()
