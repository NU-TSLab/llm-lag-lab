"""Fixed local 2026 tabular foundation models on identical participant-level inputs."""
from research import *
from methods import MethodStudy, class_from_score
import argparse, socket, importlib.metadata
sys.path.insert(0, str(OUT / 'vendor'))
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TABPFN_NO_BROWSER='1',
    TABPFN_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1',
    TABPFN_MODEL_CACHE_DIR=str(OUT / '.models'), XDG_CACHE_HOME=str(OUT / 'runtime_cache'))
import torch
from tabicl import TabICLRegressor
from tabpfn import TabPFNClassifier, TabPFNRegressor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(2)
    icl = json.loads((OUT / 'foundation/regressor_weights.json').read_text())
    pfn = json.loads((OUT / 'foundation/tabpfn_weights.json').read_text())
    assert sha(icl['path']) == icl['sha256'] and sha(pfn['path']) == pfn['sha256']
    # The loader resolves HF symlinks and otherwise loses the .safetensors suffix.
    # Copy the unchanged public file to a real, named file; do NOT disable safe loading.
    local_checkpoint = OUT / 'weights' / pfn['checkpoint']
    if not local_checkpoint.exists():
        import shutil
        with Path(pfn['path']).open('rb') as source, new_path('weights/' + pfn['checkpoint']).open('xb') as target:
            shutil.copyfileobj(source, target)
        json_new('foundation/tabpfn_local_checkpoint.json', dict(path=str(local_checkpoint),
            sha256=sha(local_checkpoint), reason='Preserve format suffix after resolving HuggingFace cache symlinks; bytes unchanged'))
    assert sha(local_checkpoint) == pfn['sha256']
    # No participant information can leave this process during model use.
    network_attempts = []
    def blocked(*a, **k):
        network_attempts.append('blocked socket connection')
        raise RuntimeError('Network disabled for research inference')
    socket.socket.connect = blocked
    socket.create_connection = blocked
    s = MethodStudy()
    specs = ['tabpfn35fast_class', 'tabpfn35fast_score', 'tabiclv2_score']
    kwargs = dict(n_estimators=4, model_path=local_checkpoint, device='cpu', random_state=42,
                  n_preprocessing_jobs=1, show_progress_bar=False, enable_torch_compile=False)
    models = {
        'tabpfn35fast_class': TabPFNClassifier(**kwargs),
        'tabpfn35fast_score': TabPFNRegressor(**kwargs),
        'tabiclv2_score': TabICLRegressor(n_estimators=4, model_path=icl['path'],
            allow_auto_download=False, checkpoint_version=icl['checkpoint'], device='cpu',
            n_jobs=2, use_amp=False, random_state=42),
    }
    rows, audits = [], []
    started = time.monotonic()
    for scope in ['old20_to_new8', 'old20_LOPO', 'all28_LOPO']:
        for fold, (train, test) in enumerate(s.d.splits(scope)):
            for family in ['text', 'audio', 'fusion']:
                x = s.matrix(train, family)
                tr = list(train)
                for method in specs:
                    model = models[method]
                    model.fit(x[tr], s.y[tr] if method.endswith('_class') else s.scores[tr])
                    for person in test:
                        score, var = np.nan, np.nan
                        if method.endswith('_class'):
                            out = model.predict_proba(x[[person]])[0]
                            p = np.zeros(3)
                            p[np.asarray(model.classes_, int)] = out
                            kind = 'Foundation classifier probabilities'
                        elif method == 'tabiclv2_score':
                            out = model.predict(x[[person]], output_type=['mean', 'variance'])
                            score = float(np.clip(out['mean'][0], 0., 100.))
                            var = float(out['variance'][0])
                            p = np.eye(3)[class_from_score([score])[0]]
                            kind = 'Class marker from score; not a class probability'
                        else:
                            score = float(np.clip(model.predict(x[[person]])[0], 0., 100.))
                            p = np.eye(3)[class_from_score([score])[0]]
                            kind = 'Class marker from score; not a class probability'
                        rows.append(dict(scope=scope, family=family, method=method,
                            participant_id=s.d.ids[person], cohort=s.d.cohort[person],
                            truth=LABELS[s.y[person]], predicted=LABELS[p.argmax()],
                            p_low=p[0], p_mid=p[1], p_high=p[2], score=score,
                            score_variance=var, actual_score=s.scores[person], probability_type=kind))
                    audits.append(dict(scope=scope, fold=fold, family=family, method=method,
                        train_people=';'.join(s.d.ids[p] for p in train), test_people=';'.join(s.d.ids[p] for p in test),
                        input_hash=__import__('hashlib').sha256(x[tr].tobytes()).hexdigest(),
                        input_features=x.shape[1], n_train=len(tr), n_query_context=1))
                    print(scope, fold, family, method, 'seconds', round(time.monotonic()-started, 1), flush=True)
                    if args.pilot:
                        csv_new('foundation/pilot_predictions.csv', rows)
                        json_new('foundation/pilot_validation.json', dict(seconds=time.monotonic()-started,
                            network_attempts=network_attempts, model=method, n_estimators=4))
                        return
            csv_new(f'foundation/folds/{scope}_{fold:02d}.csv', [r for r in rows if r['scope']==scope and r['participant_id'] in {s.d.ids[p] for p in test}])
    frame = pd.DataFrame(rows)
    summary = []
    for key, z in frame.groupby(['scope','family','method']):
        r = dict(zip(['scope','family','method'],key), **metric([LABELS.index(v) for v in z.truth],
            [LABELS.index(v) for v in z.predicted]))
        if z.score.notna().all():
            err = z.score-z.actual_score
            r.update(mae=float(abs(err).mean()), rmse=float(np.sqrt(np.mean(err**2))))
        summary.append(r)
    csv_new('foundation/predictions.csv', rows)
    csv_new('foundation/metrics.csv', summary)
    csv_new('foundation/fold_audit.csv', audits)
    json_new('foundation/validation.json', dict(seconds=time.monotonic()-started, network_attempts=network_attempts,
        shared_participant_mean_table=True, training_only_imputation_scaling=True,
        estimators=4, seed=42, tuning=False, query_context_one_person=True,
        versions={p:importlib.metadata.version(p) for p in ['torch','tabicl','tabpfn','scikit-learn']},
        note='Shared external preprocessing; model-specific internal normalization and balancing differ. Not proof of architecture-only effect.'))
    print(pd.DataFrame(summary).query("scope=='old20_to_new8'").to_string(index=False), flush=True)


if __name__=='__main__':
    main()
