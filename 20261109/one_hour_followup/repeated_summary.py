"""Paired split comparisons against BOTH selected and unchanged text baselines."""
from study import *
from sklearn.model_selection import StratifiedKFold
from create_figures import plt, save


def main():
    data = FollowData()
    eng = Engine(data)
    metrics = pd.read_csv(OUT / 'repeated/metrics.csv')
    comparisons = []
    for scope in ['all28', 'old20']:
        z = metrics[metrics.scope == scope]
        for reference_method in ['confidence', 'selected']:
            reference = z[(z.family == 'text') & (z.method == reference_method)].set_index('repeat')
            for (family, method), part in z.groupby(['family', 'method']):
                part = part.set_index('repeat').reindex(reference.index)
                diff = part.accuracy - reference.accuracy
                comparisons.append(dict(scope=scope, family=family, method=method,
                    reference='text_' + reference_method, n=len(diff),
                    mean_difference=float(diff.mean()), sd_difference=float(diff.std()),
                    minimum_difference=float(diff.min()), maximum_difference=float(diff.max()),
                    better=int((diff > 1e-12).sum()), equal=int((diff.abs() <= 1e-12).sum()),
                    worse=int((diff < -1e-12).sum())))
    csv_new('repeated/paired_against_text.csv', comparisons)
    choices = []
    checks = []
    for path in sorted((OUT / 'repeated/replicates').glob('repeat_*.json')):
        result = json.loads(path.read_text())
        frame = pd.DataFrame(result['predictions'])
        assert not frame.duplicated(['scope', 'family', 'method', 'participant_id']).any()
        prob = np.array(frame.p.tolist())
        assert np.allclose(prob.sum(1), 1.) and (prob >= 0).all()
        assert np.array_equal(prob.argmax(1), frame.predicted.to_numpy())
        assert len(frame) == (28 + 20) * 9
        for scope, pool in [('all28', np.arange(28)), ('old20', data.old)]:
            splitter = StratifiedKFold(n_splits=4, shuffle=True,
                                      random_state=2026110900 + result['repeat'])
            seen = []
            for fold, (train_idx, test_idx) in enumerate(splitter.split(pool, eng.py[pool])):
                train, test = pool[train_idx], pool[test_idx]
                assert not set(train) & set(test)
                seen.extend(test.tolist())
                selected = [r for r in result['choices'] if r['scope'] == scope and r['fold'] == fold]
                assert len(selected) == 2
                for row in selected:
                    choices.append(dict(repeat=result['repeat'], **row))
            assert sorted(seen) == sorted(pool.tolist())
            sample = frame[(frame.scope == scope) & (frame.family == 'text') & (frame.method == 'confidence')]
            assert set(sample.participant_id) == {data.ids[p] for p in pool}
            assert all(int(row.truth) == int(eng.py[data.ids.index(row.participant_id)])
                       for row in sample.itertuples())
        checks.append(dict(repeat=result['repeat'], predictions=len(frame), passed=True))
    assert len(checks) == metrics.repeat.nunique()
    csv_new('repeated/choices_all.csv', choices)
    csv_new('verification/repeated_predictions.csv', checks)
    freq = pd.DataFrame(choices).groupby(['scope', 'family', 'rule', 'calibrated']).size().reset_index(name='count')
    csv_new('repeated/choice_frequency.csv', freq)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    items = [('text', 'selected', 'テキスト\n集約選択'),
             ('fusion', 'confidence', '統合\n従来重み'),
             ('fusion', 'selected', '統合\n集約選択'),
             ('choose_text_or_fusion', 'selected', '入力も\n学習側選択')]
    for ax, scope, label in zip(axes, ['old20', 'all28'], ['旧20名内の4分割', '全28名内の4分割']):
        z = metrics[metrics.scope == scope]
        ref = z[(z.family == 'text') & (z.method == 'confidence')].set_index('repeat').accuracy
        values = []
        for family, method, _ in items:
            acc = z[(z.family == family) & (z.method == method)].set_index('repeat').accuracy
            values.append(100 * (acc - ref).to_numpy())
        bp = ax.boxplot(values, tick_labels=[x[2] for x in items], showfliers=False, patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('#c7dce9')
        ax.axhline(0, color='#777777', linewidth=1)
        ax.set_title(label)
        ax.grid(axis='y', alpha=.22)
    axes[0].set_ylabel('従来テキストに対するAccuracy差（ポイント）')
    fig.suptitle('参加者分割を変えたときの比較')
    fig.text(.5, .015, f'各{len(checks)}反復・被験者単位4分割／LR C=0.1固定／集約・校正は学習側で選択\n'
             '同じ人の反復使用。箱は分割によるばらつきであり、未知参加者の信頼区間ではない。',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .96))
    save(fig, '図5_反復分割_従来テキストとの差')
    json_new('repeated/additional_validation.json', dict(completed_repeats=len(checks),
        rows_per_repeat=432, heldout_ids_once_per_method=True,
        reference_methods=['text_confidence', 'text_selected'],
        warning='Repeated use of the same people; not independent external evaluation.'))
    print('Validated repeated comparisons:', len(checks), flush=True)


if __name__ == '__main__':
    main()
