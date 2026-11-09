"""Inference-time missing-one-answer stress; training always keeps all six answers."""
from study import *
from run_feature_unit import UnitEngine
from scipy.special import softmax


def main():
    d = FollowData()
    answer = Engine(d)
    unit = UnitEngine(d)
    rows = []
    for scope in ['old20_LOPO', 'all28_LOPO', 'old20_to_new8']:
        for train, test in d.splits(scope):
            for family in ['text', 'fusion']:
                x = d.matrix(train, family)
                tr = d.rows(train)
                clf = classifier().fit(x[tr], answer.y[tr])
                raw = clf.predict_proba(x)
                logits = clf.decision_function(x)
                original = d.inputs(train, family)
                means = np.array([original[d.person_rows[p]].mean(0) for p in range(28)])
                scaler = make_pipeline(SimpleImputer(strategy='median'), RobustScaler()).fit(means[list(train)])
                person_clf = classifier().fit(scaler.transform(means)[list(train)],
                                              answer.py[list(train)],
                                              sample_weight=np.repeat(6., len(train)))
                for person in test:
                    full = d.person_rows[person]
                    for absent in [-1, 0, 1, 2, 3, 4, 5]:
                        take = full if absent == -1 else full[d.q[full] != absent]
                        variants = dict(confidence=aggregate(raw[take]),
                            uniform=aggregate(raw[take], 'uniform'),
                            mean_logits=softmax(logits[take].mean(0)),
                            person_mean=person_clf.predict_proba(
                                scaler.transform(original[take].mean(0, keepdims=True)))[0])
                        for method, prob in variants.items():
                            rows.append(dict(scope=scope, family=family, method=method,
                                participant_id=d.ids[person], absent_question='none' if absent == -1 else f'q{absent + 1}',
                                truth=LABELS[answer.py[person]], predicted=LABELS[prob.argmax()],
                                p_low=prob[0], p_mid=prob[1], p_high=prob[2]))
    frame = pd.DataFrame(rows)
    csv_new('missing_answer/predictions.csv', frame)
    metrics = []
    people = []
    for (scope, family, method, absent), z in frame.groupby(['scope', 'family', 'method', 'absent_question']):
        truth = np.array([LABELS.index(a) for a in z.truth])
        p = z[['p_low', 'p_mid', 'p_high']].to_numpy()
        metrics.append(dict(scope=scope, family=family, method=method, absent_question=absent,
                            **metric(truth, p.argmax(1))))
    for (scope, family, method, participant), z in frame.groupby(['scope', 'family', 'method', 'participant_id']):
        base = z[z.absent_question == 'none'].iloc[0]
        dropped = z[z.absent_question != 'none']
        people.append(dict(scope=scope, family=family, method=method, participant_id=participant,
            truth=base.truth, full_prediction=base.predicted,
            full_correct=bool(base.truth == base.predicted),
            changes=int((dropped.predicted != base.predicted).sum()),
            correct_after_drop=int((dropped.predicted == dropped.truth).sum()),
            changed_questions=';'.join(dropped[dropped.predicted != base.predicted].absent_question)))
    csv_new('missing_answer/metrics.csv', metrics)
    csv_new('missing_answer/person_stability.csv', people)
    json_new('missing_answer/validation.json', dict(same_model_C=.1, class_weight='balanced',
        training_answers_per_person=6, missing_only_at_inference=True,
        original_inputs_unchanged=True, cases_per_model=7,
        warning='All six question omissions reported. Not a method to choose questions using their known accuracy.'))
    print(pd.DataFrame(metrics).query("scope=='old20_to_new8' and family=='fusion'")
          [['method', 'absent_question', 'correct', 'n']].to_string(index=False))


if __name__ == '__main__':
    main()
