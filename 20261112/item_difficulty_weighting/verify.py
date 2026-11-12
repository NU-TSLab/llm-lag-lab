"""Verify new scoring arithmetic, strict scoring isolation, ratio inputs and saved predictions."""
from run import *
import ast,re


def main():
    d=Data();src=pd.read_csv(HERE/'正誤行列_匿名.csv').set_index('participant_id');X=src.loc[d.ids,[f'item{i}' for i in range(1,26)]].to_numpy()
    new=pd.read_csv(HERE/'再採点_全28名.csv').set_index('participant_id').loc[d.ids]
    gs,gy,w,p=scoring(X,range(28));assert np.allclose(gs,new['再採点点数']) and np.isclose(w.sum(),100)
    assert np.array_equal(4*X.sum(1),d.scores) and np.array_equal(gy,[LABELS.index(s) for s in new['新クラスタ']])
    counts=X.sum(0)
    for i in range(25):
        for j in range(25):
            if counts[i]<counts[j]:assert w[i]>w[j]
    from experiment import a
    j=list(a.r.F).index('internal_speech_ratio');refits=0;checked=0
    original=np.load(HERE.parent/'repeated_holdout22_6/predictions_and_models.npz');oldtrain=original['train_people'];oldtest=original['test_people'];oldprob=original['probabilities']
    for scope in ['LOPO28','holdout22_6']:
        archive=np.load(HERE/f'{scope}_predictions_ratio_final.npz');z={key:archive[key] for key in archive.files};q=z['probabilities'];te=z['test_people']
        assert np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(-1),1)
        if scope=='holdout22_6':
            assert np.array_equal(te,oldtest) and len(te)==len(set(tuple(r) for r in te))==20000
            assert np.allclose(q[:,0,:3],oldprob)
            selected=np.linspace(0,19999,30,dtype=int)
        else:selected=np.arange(28)
        for b in selected:
            tr=tuple(oldtrain[b]) if scope=='holdout22_6' else tuple(i for i in range(28) if i not in te[b])
            assert not set(tr)&set(te[b]);fs,fy,fp,_=scoring(X,tr)
            assert np.allclose(z['training_item_points'][b],fp) and np.allclose(z['all_scores'][b,2],fs) and np.array_equal(z['all_labels'][b,2],fy)
            # Changing held-out responses cannot change training-derived scoring weights.
            modified=X.copy();modified[te[b]]=1-modified[te[b]];_,_,fp2,_=scoring(modified,tr);assert np.allclose(fp,fp2)
            for s,sc,y in [(0,d.scores,d.coarse),(1,gs,gy),(2,fs,fy)]:
                assert np.array_equal(z['truth'][b,s],y[te[b]]) and np.allclose(z['all_scores'][b,s],sc)
            tx=d.matrix(tr,'text');au=d.matrix(tr,'audio');fu=d.matrix(tr,'fusion');mats=[tx,au,fu,au[:,[j]],np.c_[tx,au[:,[j]]]]
            trrows=d.rows(tr);terows=np.concatenate([d.person_rows[i] for i in te[b]])
            for s in range(3):
                for f,mat in enumerate(mats):
                    raw,ok,nit,present=predict_model(mat,trrows,terows,z['all_labels'][b,s],d.who);assert ok
                    actual=aggregate_batch(raw,len(te[b]));assert np.allclose(actual,q[b,s,f],atol=1e-10)
                    refits+=1
            checked+=1;d.matrices.clear()
    protected=pd.read_csv(HERE.parent/'hierarchical_class_granularity/protected_before.csv');assert all(sha(r.path)==r.sha256 for r in protected.itertuples())
    for f in HERE.glob('*.py'):ast.parse(f.read_text())
    report=(HERE/'難易度重み付け再採点_検証報告.md').read_text()
    for link in re.findall(r'\]\(([^)]+)\)',report):
        if not link.startswith('http'):assert (HERE/link).is_file(),link
    assert len(list((HERE/'figures').glob('*')))==15
    import openpyxl
    book=openpyxl.load_workbook(HERE/'再採点_一覧.xlsx',read_only=True,data_only=True)
    assert book['再採点一覧'].max_row==29 and book['問題別配点'].max_row==26;book.close()
    json_new('validation_final.json',dict(formal_original_scores_match=True,weighted_score_arithmetic_verified=True,
        harder_items_strictly_higher_points=True,score_maximum100=True,classification_before_rounding=True,
        single_feature='internal_speech_ratio',checked_refit_folds=checked,checked_refit_models=refits,
        all_refit_probabilities_match=True,train_only_weights_invariant_to_test_response_mutation=True,
        repeated_splits_identical_to_previous20000=True,old_three_feature_predictions_reproduced=True,
        protected_files_unchanged=len(protected),figures_excel_report_links_valid=True,no_original_files_edited=True))
    manifest=[dict(path=str(f.relative_to(HERE)),sha256=sha(f),bytes=f.stat().st_size) for f in HERE.rglob('*') if f.is_file() and 'runtime_cache' not in f.parts]
    csv_new('artifact_manifest.csv',manifest)
    print('PASS: scoring, monotonic weights, ratio-only inputs, train-only scoring isolation,',refits,'refit models, old source hashes, outputs.')


if __name__=='__main__':main()
