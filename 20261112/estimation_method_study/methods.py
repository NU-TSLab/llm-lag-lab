"""Finite candidate study: nested participant CV, same input information, new estimators."""
from research import *
from sklearn.preprocessing import SplineTransformer, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.svm import SVC
from sklearn.metrics.pairwise import rbf_kernel
from scipy.special import softmax, ndtr

CONFIG = {
    'lr_mean': [dict(C=c) for c in [.1, .03, .3, 1.]],
    'spline_gam': [dict(C=c, knots=3, degree=2) for c in [.1, .03, .3, 1.]],
    'quadratic': [dict(C=c) for c in [.1, .03, .3, 1.]],
    'svc_mean': [dict(C=c, gamma=g) for c in [1., .1, 10.] for g in [.5, 2.]],
    'bag_kernel': [dict(gamma=g, alpha=a) for g in [.5, .1, 2.] for a in [.1, 1., .01, 10.]],
    'matched_kernel': [dict(gamma=g, alpha=a) for g in [.5, .1, 2.] for a in [.1, 1., .01, 10.]],
    'ridge_score': [dict(alpha=a) for a in [1., .1, 10., 100.]],
    'gp_score': [dict(gamma=g, noise_sd=n) for g in [.5, .1, 2.] for n in [4., 8.]],
}
REGRESSION = {'ridge_score', 'gp_score'}


def class_from_score(y):
    return np.where(np.asarray(y) < 36., 0, np.where(np.asarray(y) < 56., 1, 2))


class MethodStudy:
    def __init__(self):
        self.d = FollowData()
        self.e = Engine(self.d)
        self.y = self.e.py
        scores = pd.read_csv(ROOT / '20261109/two_hour_research_audit/score_regression/official_scores.csv')
        self.scores = scores.set_index('participant_id').reindex(self.d.ids).official_score.to_numpy(float)
        assert np.isfinite(self.scores).all() and np.array_equal(class_from_score(self.scores), self.y)
        self.matrices, self.bags, self.transformations, self.kernels, self.cache = {}, {}, {}, {}, {}
        self.fits = 0

    def matrix(self, train, family):
        key = (tuple(sorted(train)), family)
        if key not in self.matrices:
            raw = self.d.inputs(train, family)
            person = np.array([raw[self.d.person_rows[p]].mean(0) for p in range(28)])
            prep = make_pipeline(SimpleImputer(strategy='median'), RobustScaler()).fit(person[list(train)])
            self.matrices[key] = prep.transform(person)
        return self.matrices[key]

    def bag(self, train, family):
        key = (tuple(sorted(train)), family)
        if key not in self.bags:
            # Scale answer rows on training answers, not on other evaluation participants.
            arr = self.d.matrix(train, family)
            self.bags[key] = np.array([arr[self.d.person_rows[p]] for p in range(28)])
        return self.bags[key]

    def representation(self, train, family, method):
        key = (tuple(sorted(train)), family, method)
        if key not in self.transformations:
            x = self.matrix(train, family)
            if method == 'spline_gam':
                transform = SplineTransformer(n_knots=3, degree=2, include_bias=False, extrapolation='linear')
                x = transform.fit(x[list(train)]).transform(x)
            elif method == 'quadratic':
                x = PolynomialFeatures(degree=2, include_bias=False).fit_transform(x)
            self.transformations[key] = x
        return self.transformations[key]

    def kernel(self, train, family, method, gamma):
        key = (tuple(sorted(train)), family, method, gamma)
        if key not in self.kernels:
            if method in ['bag_kernel', 'matched_kernel']:
                x = self.bag(train, family)
                p = x.shape[-1]
                if method == 'bag_kernel':
                    k = rbf_kernel(x.reshape(168, p), gamma=gamma / p).reshape(28, 6, 28, 6).mean((1, 3))
                else:
                    k = sum(rbf_kernel(x[:, q], gamma=gamma / p) for q in range(6)) / 6.
            else:
                x = self.matrix(train, family)
                k = rbf_kernel(x, gamma=gamma / x.shape[1])
            assert np.allclose(k, k.T) and np.linalg.eigvalsh(k).min() > -1e-7
            self.kernels[key] = k
        return self.kernels[key]

    def predict(self, train, family, method, config):
        train = tuple(sorted(train))
        key = (train, family, method, config)
        if key in self.cache:
            return self.cache[key]
        c = CONFIG[method][config]
        tr = np.array(train)
        yy = self.y[tr]
        estimate = np.full(28, np.nan)
        uncertainty = np.full(28, np.nan)
        if method in ['lr_mean', 'spline_gam', 'quadratic', 'svc_mean']:
            x = self.representation(train, family, method)
            if method == 'svc_mean':
                model = SVC(C=c['C'], gamma=c['gamma'] / x.shape[1], class_weight='balanced')
                model.fit(x[tr], yy)
                value = model.decision_function(x)
                pred = model.predict(x)
                # Explicit one-hot markers, not claimed to be calibrated SVC probabilities.
                prob = np.eye(3)[pred]
            else:
                model = classifier(c['C'], 'balanced').fit(x[tr], yy, sample_weight=np.repeat(6., len(tr)))
                assert model.n_iter_.max() < 3000
                prob = model.predict_proba(x)
                value = model.decision_function(x)
        elif method in ['bag_kernel', 'matched_kernel']:
            k = self.kernel(train, family, method, c['gamma'])
            target = np.eye(3)[yy]
            count = np.bincount(yy, minlength=3)
            weight = len(tr) / (3 * count[yy])
            sw = np.sqrt(weight)
            coef = np.linalg.solve(sw[:, None] * k[np.ix_(tr, tr)] * sw[None, :] + c['alpha'] * np.eye(len(tr)), sw[:, None] * target)
            value = (k[:, tr] * sw[None, :]) @ coef
            prob = softmax(value, axis=1)  # Score normalization only, not a calibration claim.
        elif method == 'ridge_score':
            x = self.matrix(train, family)
            model = Ridge(alpha=c['alpha']).fit(x[tr], self.scores[tr])
            estimate = np.clip(model.predict(x), 0., 100.)
            prob = np.eye(3)[class_from_score(estimate)]
            value = prob.copy()
        elif method == 'gp_score':
            k = self.kernel(train, family, method, c['gamma'])
            center = self.scores[tr].mean()
            # Prior function SD fixed at 20 points; observation noise is explicitly in score points.
            cov = 400 * k[np.ix_(tr, tr)] + c['noise_sd'] ** 2 * np.eye(len(tr))
            coef = np.linalg.solve(cov, self.scores[tr] - center)
            estimate = np.clip(center + 400 * k[:, tr] @ coef, 0., 100.)
            var = 400 - np.sum((400 * k[:, tr]) * np.linalg.solve(cov, 400 * k[tr]).T, axis=1)
            uncertainty = np.sqrt(np.maximum(var, 0.) + c['noise_sd'] ** 2)
            # Classification uses the predicted score and original boundaries, NOT class probability argmax.
            prob = np.eye(3)[class_from_score(estimate)]
            value = np.c_[ndtr((36 - estimate) / uncertainty),
                          ndtr((56 - estimate) / uncertainty) - ndtr((36 - estimate) / uncertainty),
                          1 - ndtr((56 - estimate) / uncertainty)]
        else:
            raise ValueError(method)
        result = dict(p=prob, values=value, scores=estimate, sd=uncertainty)
        self.cache[key] = result
        self.fits += 1
        return result

    def choose(self, train, family, method):
        choices = []
        for config in range(len(CONFIG[method])):
            probs, scores = [], []
            for person in train:
                inner = tuple(p for p in train if p != person)
                out = self.predict(inner, family, method, config)
                probs.append(out['p'][person])
                scores.append(out['scores'][person])
            m = metric(self.y[list(train)], np.array(probs).argmax(1))
            if method in REGRESSION:
                errors = np.asarray(scores) - self.scores[list(train)]
                m.update(mae=float(abs(errors).mean()), rmse=float(np.sqrt(np.mean(errors ** 2))))
                rank = (-m['mae'], -m['rmse'], -config)
            else:
                rank = (m['macro_f1'], m['balanced_accuracy'], m['accuracy'], -config)
            choices.append(dict(config=config, rank=rank, **m))
        return max(choices, key=lambda a: a['rank']), choices


def main():
    s = MethodStudy()
    json_new('candidate_protocol.json', dict(configurations=CONFIG, families=['text', 'audio', 'fusion'],
        classification_selection='training-person LOPO: MacroF1, balanced accuracy, accuracy, fixed order',
        regression_selection='training-person LOPO: MAE, RMSE, fixed order',
        cutoffs=[36., 56.], score_source='Official workbook ★考慮無し as independently checked in previous audit',
        kernel_weights='one-hot multi-output kernel ridge, balanced training-person class weights',
        gp_prior_sd_points=20., gp_optimizer=False, sample_unit='one person with six answers',
        caution='Fixed old VAD and features have previous exploration history. New8 already seen.'))
    rows, choices, inner_rows = [], [], []
    started = time.monotonic()
    for scope in ['old20_LOPO', 'all28_LOPO', 'old20_to_new8']:
        for fold, (train, test) in enumerate(s.d.splits(scope)):
            for family in ['text', 'audio', 'fusion']:
                # Reproduce exact legacy per-answer LR plus confidence aggregation.
                raw = s.e.raw(train, family)
                for person in test:
                    pp = aggregate(raw[s.d.person_rows[person]])
                    rows.append(dict(scope=scope, stage='fixed', family=family, method='legacy_answer_lr',
                        participant_id=s.d.ids[person], cohort=s.d.cohort[person], truth=LABELS[s.y[person]],
                        predicted=LABELS[pp.argmax()], p_low=pp[0], p_mid=pp[1], p_high=pp[2],
                        probability_type='LR confidence-pooled probabilities', score=np.nan, score_sd=np.nan,
                        config=0, actual_score=s.scores[person]))
                for method in CONFIG:
                    winner, candidates = s.choose(train, family, method)
                    for candidate in candidates:
                        inner_rows.append(dict(scope=scope, fold=fold, family=family, method=method,
                            **{k:v for k,v in candidate.items() if k != 'rank'}))
                    choices.append(dict(scope=scope, fold=fold, family=family, method=method,
                        config=winner['config'], train_people=';'.join(s.d.ids[p] for p in train),
                        test_people=';'.join(s.d.ids[p] for p in test)))
                    for stage, config in [('fixed', 0), ('nested', winner['config'])]:
                        out = s.predict(train, family, method, config)
                        kind = 'LR probabilities' if method in ['lr_mean', 'spline_gam', 'quadratic'] else 'uncalibrated score normalization or prediction marker'
                        for person in test:
                            pp = out['p'][person]
                            rows.append(dict(scope=scope, stage=stage, family=family, method=method,
                                participant_id=s.d.ids[person], cohort=s.d.cohort[person], truth=LABELS[s.y[person]],
                                predicted=LABELS[pp.argmax()], p_low=pp[0], p_mid=pp[1], p_high=pp[2],
                                probability_type=kind, score=out['scores'][person], score_sd=out['sd'][person],
                                config=config, actual_score=s.scores[person]))
            if (fold + 1) % 4 == 0 or scope == 'old20_to_new8':
                print(scope, fold + 1, 'fits', s.fits, 'seconds', round(time.monotonic() - started, 1), flush=True)
        csv_new(f'main/{scope}_predictions.csv', rows_for_scope(rows, scope))
    frame = pd.DataFrame(rows)
    summaries = []
    for key, z in frame.groupby(['scope', 'stage', 'family', 'method']):
        pp = z[['p_low', 'p_mid', 'p_high']].to_numpy()
        result = dict(zip(['scope', 'stage', 'family', 'method'], key),
            **metric([LABELS.index(x) for x in z.truth], pp.argmax(1)))
        if z.score.notna().all():
            err = z.score - z.actual_score
            result.update(mae=float(abs(err).mean()), rmse=float(np.sqrt(np.mean(err ** 2))))
        summaries.append(result)
    csv_new('main/predictions.csv', frame)
    csv_new('main/metrics.csv', summaries)
    csv_new('main/choices.csv', choices)
    csv_new('main/inner_scores.csv', inner_rows)
    json_new('main/validation.json', dict(seconds=time.monotonic() - started, fits=s.fits,
        existing_classes_match_official_scores=True, participants_disjoint=True,
        all_preprocessing_train_only=True, main_target='person P', external_inference=False))
    print(pd.DataFrame(summaries).query("scope=='old20_to_new8' and family=='fusion'")
          [['method','stage','correct','n','macro_f1']].to_string(index=False), flush=True)


def rows_for_scope(rows, scope):
    return [r for r in rows if r['scope'] == scope]


if __name__ == '__main__':
    main()
