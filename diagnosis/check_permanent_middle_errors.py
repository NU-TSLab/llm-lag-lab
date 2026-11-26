"""Replay every saved 22/6 fold for P002/P026 without fitting a new classifier."""
import json
from pathlib import Path

from run import Data, ex, np, pd, sha, write
from scipy.special import softmax
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE = ROOT/'20261112/repeated_holdout22_6/predictions_and_models.npz'
COMMON = ROOT/'20261112/item_difficulty_weighting'
ONSET = HERE/'manual_onset_sensitivity/聴取時刻と自動検出の照合.csv'
OUT = HERE/'permanent_middle_error_check'
TARGET = ('P002', 'P026')
FEATURES = ('文章難易度', '専門語彙難易度', '発声待ち時間', '平均連続発話時間', '内部発話割合')
CLASSES = ('低','中','高')
SUBSETS = ((np.arange(1, 64)[:, None] >> np.arange(6)) & 1).astype(float)


def conf_weight(p):
    order = np.sort(p, axis=-1)
    raw = np.maximum(order[..., -1]-order[..., -2], .05)
    return raw / raw.sum(-1, keepdims=True)


def pool(p):
    return np.einsum('...q,...qc->...c', conf_weight(p), p)


def stats(rows, pid, method, p, original=None):
    p = np.asarray(p)
    pred = p.argmax(-1)
    gap = p[:, 1]-p[:, 0]
    rows.append(dict(participant_id=pid, method=method, evaluations=len(p),
                     predicted_low=int(sum(pred==0)), predicted_mid=int(sum(pred==1)),
                     predicted_high=int(sum(pred==2)), p_low_mean=p[:,0].mean(),
                     p_mid_mean=p[:,1].mean(), p_high_mean=p[:,2].mean(),
                     mid_minus_low_mean=gap.mean(),
                     mid_minus_low_delta_vs_original=(gap-(original[:,1]-original[:,0])).mean()
                         if original is not None else None))


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    files = [ARCHIVE, ONSET, COMMON/'participant_metrics_final.csv', COMMON/'再採点_全28名.csv']
    before = {p: sha(p) for p in files}
    z = np.load(ARCHIVE)
    test, train, ids = z['test_people'], z['train_people'], z['person_ids'].tolist()
    probs, answers, weights = z['probabilities'], z['answer_probabilities'], z['answer_weights']
    coef, intercept = z['coefficients_scaled'][:,2], z['intercepts_scaled'][:,2]
    d = Data()
    assert ids == d.ids and np.array_equal(d.coarse, z['truth']) and (test.shape == (20000, 6))
    assert list(z['families']) == ['text','audio','fusion']
    listen = pd.read_csv(ONSET).query("participant_id=='P026' and question=='q2'").iloc[0]
    onset_grid = np.linspace(listen.human_content_lo, listen.human_content_hi, 21)
    depth, cases, ablations, grid, ablation_detail = [], [], [], [], []
    max_error = 0.
    for pid in (*TARGET, 'P004', 'P011'):
        i = ids.index(pid)
        assert d.coarse[i] == 1
        run, pos = np.where(test == i)
        p = answers[run, 2, pos]
        w = weights[run, 2, pos]
        original = probs[run, 2, pos]
        assert np.allclose(w, conf_weight(p)) and np.allclose(original, pool(p))
        for j, mode in enumerate(['テキストのみ', '音声のみ', '統合（元の加重平均）']):
            stats(cases, pid, mode, probs[run,j,pos])
        stats(cases, pid, '統合（6回答を均等平均）', p.mean(1), original)
        # Normalization of the subset weights has no effect on argmax.
        sub_score = np.einsum('sq,rq,rqc->rsc', SUBSETS, w, p)
        sub_wins = (sub_score.argmax(-1) == 1)
        sub_wins_equal = np.einsum('sq,rqc->rsc', SUBSETS, p).argmax(-1) == 1
        no_low_escape = (p[:,:,1] < p[:,:,0]).all(1)
        depth.append(dict(participant_id=pid, evaluations=len(run),
                          n_folds_all_six_middle_below_low=int(no_low_escape.sum()),
                          n_folds_any_answer_middle_argmax=int((p.argmax(-1)==1).any(1).sum()),
                          n_folds_any_subset_middle=int(sub_wins.any(1).sum()),
                          n_folds_any_subset_middle_equal=int(sub_wins_equal.any(1).sum()),
                          n_folds_omit_q6_middle=int(sub_wins[:,30].sum())))
        for q in range(6):
            stats(ablations, pid, f'q{q+1}', p[:,q])
            ablations[-1].update(mean_weight=w[:,q].mean(),
                                 mean_weighted_mid_minus_low=(w[:,q]*(p[:,q,1]-p[:,q,0])).mean())
        if pid not in TARGET:
            continue
        neutral_columns = {f'{f}のみ基準値': [j] for j, f in enumerate(FEATURES)}
        neutral_columns.update({'音声3特徴すべて基準値': [2,3,4], 'テキスト2特徴すべて基準値': [0,1]})
        response = {k: [] for k in neutral_columns}
        response['q6のみ内部発話割合を基準値'] = []
        rec = []
        if pid == 'P026':
            center_predictions = []
        for b, j in zip(run, pos):
            tr = d.rows(train[b])
            assert i not in train[b] and set(train[b]).isdisjoint(test[b])
            rows = d.person_rows[i]
            # Same training-only relative normalization/centering and robust scaling as the archive.
            x0 = np.c_[d.g['text'], ex.a.r.prep(d.v,tr)]
            scaling = make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(x0[tr])
            x = scaling.transform(x0[rows])
            logits = x@coef[b].T+intercept[b]
            delta = float(abs(softmax(logits, axis=-1)-answers[b,2,j]).max())
            max_error = max(max_error, delta)
            assert delta < 1e-9
            for name, cols in neutral_columns.items():
                alt = x.copy()
                alt[:,cols] = 0.
                response[name].append(pool(softmax(alt@coef[b].T+intercept[b],axis=-1)))
            alt=x.copy()
            alt[5,4]=0
            response['q6のみ内部発話割合を基準値'].append(pool(softmax(alt@coef[b].T+intercept[b],axis=-1)))
            if pid == 'P026':
                qrow = rows[1]
                floor = max(.1*np.median(abs(d.reference[tr,0])),.001)
                assert np.isclose(d.raw[qrow,0],listen.detector_onset_s)
                slope = 1/((abs(d.reference[qrow,0])+floor)*scaling[-1].scale_[2])
                perturbed_logits = np.broadcast_to(logits, (len(onset_grid),6,3)).copy()
                perturbed_logits[:,1,:] += (onset_grid-d.raw[qrow,0])[:,None]*slope*coef[b,:,2]
                changed = pool(softmax(perturbed_logits,axis=-1))
                center_predictions.append(changed[10])
                rec.append(changed.argmax(-1)==1)
        for method, cf in response.items():
            stats(cases, pid, '統合：'+method, np.array(cf), original)
            for b, baseline, alt in zip(run, original, cf):
                ablation_detail.append(dict(participant_id=pid, trial=int(b)+1, method=method,
                           original_pred=CLASSES[baseline.argmax()], new_pred=CLASSES[alt.argmax()],
                           mid_minus_low_delta=(alt[1]-alt[0])-(baseline[1]-baseline[0])))
        if pid == 'P026':
            stats(cases,pid,'統合：q2の発声待ちを聴取6.10秒に差し替え',np.array(center_predictions),original)
            rec = np.array(rec)
            grid.append(dict(participant_id=pid, evaluations=len(run), candidate_seconds=len(onset_grid),
                             min_s=onset_grid.min(), max_s=onset_grid.max(), models_any_middle=int(rec.any(1).sum()),
                             models_all_middle=int(rec.all(1).sum()), all_grid_middle_count=int(rec.sum())))
        print(pid,len(run),'verified',flush=True)

    # Sensitivity to the definition of truth, not a model improvement measure.
    weighted = pd.read_csv(COMMON/'participant_metrics_final.csv')
    detail = pd.read_csv(COMMON/'再採点_全28名.csv').set_index('participant_id')
    relabel = []
    for pid in TARGET:
        ww = weighted[(weighted.participant_id==pid) & (weighted.scope=='holdout22_6') &
                      (weighted.scheme=='weighted_all28') & (weighted.model=='fusion3')].iloc[0]
        meta = detail.loc[pid]
        relabel.append(dict(participant_id=pid, original_score=meta['元点数'], new_score=meta['再採点点数'],
                            original_truth=meta['元クラスタ'], new_truth=meta['新クラスタ'],
                            evaluations=ww.evaluations, correct=int(round(ww.accuracy*ww.evaluations)),
                            accuracy=ww.accuracy))
    assert all(sha(p)==s for p,s in before.items())
    OUT.mkdir(exist_ok=False)
    for name, block in [('モデル・置換別の判定.csv', cases), ('全63通りの回答選択の集計.csv', depth),
                        ('設問ごとの予測と平均集約重み.csv', ablations), ('特徴置換の分割別結果.csv', ablation_detail),
                        ('P026_q2の聴取範囲の感度.csv', grid), ('参考_再採点への感度.csv', relabel)]:
        write(OUT,name,block)
    (OUT/'validation.json').write_text(json.dumps(dict(
        baseline_answer_probability_max_error=max_error, archive_hashes_unchanged=True, models_refit=0,
        original_folds=20000, target_exposures={p:int((test==ids.index(p)).sum()) for p in TARGET},
        neutral_value='Zero after training-fitted RobustScaler; training median of processed value',
        subset_rule='All 63 nonempty subsets; probabilities unchanged, only kept-answer weights reused and renormalized; uniform rerun also recorded',
        manual_replacement='Only P026 q2 raw onset changed to 6.0–6.2 s with 0.01 s grid; other VAD features, training and coefficients fixed',
        caveat='Counterfactual within frozen model; not causal effects about participants and not a model improvement estimate'
    ),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
