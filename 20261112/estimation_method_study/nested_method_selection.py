"""Select the estimator itself without looking at its outer heldout prediction."""
from research import *
from methods import CONFIG


def main():
    d = FollowData()
    e = Engine(d)
    pred = pd.read_csv(OUT / 'main/predictions.csv')
    chosen = pd.read_csv(OUT / 'main/choices.csv')
    scored = pd.read_csv(OUT / 'main/inner_scores.csv')
    rows, audits, candidates = [], [], []
    order = ['legacy_answer_lr'] + list(CONFIG)
    for scope in ['old20_LOPO', 'all28_LOPO', 'old20_to_new8']:
        for fold, (train, test) in enumerate(d.splits(scope)):
            available = []
            for family in ['text', 'audio', 'fusion']:
                pp = []
                for person in train:
                    inner = tuple(i for i in train if i != person)
                    pp.append(aggregate(e.raw(inner, family)[d.person_rows[person]]))
                m = metric(e.py[list(train)], np.array(pp).argmax(1))
                available.append(dict(family=family, method='legacy_answer_lr', config=0, **m))
                for method in CONFIG:
                    c = chosen[(chosen.scope == scope) & (chosen.fold == fold) &
                               (chosen.family == family) & (chosen.method == method)].iloc[0]
                    z = scored[(scored.scope == scope) & (scored.fold == fold) &
                               (scored.family == family) & (scored.method == method) &
                               (scored.config == c.config)].iloc[0]
                    available.append(dict(family=family, method=method, config=int(c.config),
                        macro_f1=float(z.macro_f1), balanced_accuracy=float(z.balanced_accuracy), accuracy=float(z.accuracy)))
            candidates.extend(dict(scope=scope, fold=fold, **r) for r in available)
            for selection, pool in [('text_methods', [r for r in available if r['family']=='text']),
                                    ('fusion_methods', [r for r in available if r['family']=='fusion']),
                                    ('all_inputs_methods', available)]:
                winner = max(pool, key=lambda r: (r['macro_f1'], r['balanced_accuracy'], r['accuracy'],
                    -order.index(r['method']), r['family']=='text', r['family']=='audio'))
                source = pred[(pred.scope==scope) & (pred.family==winner['family']) &
                    (pred.method==winner['method']) &
                    (pred.stage==('fixed' if winner['method']=='legacy_answer_lr' else 'nested')) &
                    pred.participant_id.isin([d.ids[p] for p in test])].copy()
                assert len(source)==len(test)
                for r in source.to_dict('records'):
                    r.update(selection=selection, selected_method=winner['method'], selected_family=winner['family'])
                    rows.append(r)
                audits.append(dict(scope=scope, fold=fold, selection=selection,
                    selected_method=winner['method'], selected_family=winner['family'],
                    config=winner['config'], inner_f1=winner['macro_f1'],
                    train_people=';'.join(d.ids[p] for p in train), test_people=';'.join(d.ids[p] for p in test)))
    f = pd.DataFrame(rows)
    result = []
    for key, z in f.groupby(['scope','selection']):
        result.append(dict(zip(['scope','selection'],key), **metric([LABELS.index(a) for a in z.truth],
            [LABELS.index(a) for a in z.predicted])))
    csv_new('selection/predictions.csv', rows)
    csv_new('selection/choices.csv', audits)
    csv_new('selection/inner_candidates.csv', candidates)
    csv_new('selection/metrics.csv', result)
    print(pd.DataFrame(result).to_string(index=False))


if __name__=='__main__':
    main()
