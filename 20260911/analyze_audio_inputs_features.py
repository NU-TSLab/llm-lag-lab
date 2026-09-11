"""Reuse the ASCOE feature definitions; keep all source audio read-only."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import librosa
import extract_ascoe_comprehensive_features as base
import extract_ascoe_supplemental_features as supplement

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'audio_inputs'
OUT = Path(__file__).resolve().parent / 'audio_inputs_feature_analysis'
META = ['response_id', 'participant_id', 'question_type', 'question_number',
        'question_id', 'audio_file', 'sample_rate_analysis', 'transcript_encoding',
        'recording_kind', 'transcript_available']
TEXT = ['transcript_characters', 'transcript_chars_per_total_second', 'transcript_chars_per_speech_second']
KEYS = ['duration_seconds', 'speech_ratio', 'pause_over_0_5_per_minute', 'f0_hz_mean',
        'f0_percentile_range_hz', 'rms_mean', 'onset_per_minute',
        'spectral_entropy_std', 'spectral_flux_mean', 'jitter_frame_period_proxy',
        'shimmer_frame_proxy', 'formant_f1_hz_mean']


def metadata(path):
    match = re.fullmatch(r'(.+)_q([1-6])', path.stem)
    if match:
        return match[1], 'answer', 'q' + match[2], int(match[2])
    match = re.fullmatch(r'(.+)_(normal|noraml)', path.stem)
    if match and path.parent.name == 'normal':
        return match[1], 'normal', 'normal', 0
    raise ValueError(f'Unrecognized filename: {path}')


class NamePattern:
    def __init__(self, participant, kind, qnum):
        self.values = {1: participant, 2: 'q' if kind == 'answer' else 'normal', 3: str(qnum)}

    def fullmatch(self, name):
        return self

    def group(self, number):
        return self.values[number]


ORIGINAL_READ = base.read_text
ORIGINAL_PYIN = librosa.pyin


def extract_one(filename):
    path = Path(filename)
    participant, kind, question, qnum = metadata(path)
    base.PAT = NamePattern(participant, kind, qnum)
    base.read_text = lambda p: ORIGINAL_READ(p) if p.exists() else ('', 'missing')
    # Both existing extractors use identical pyin settings; reuse within one file.
    cache = []
    def cached_pyin(*args, **kwargs):
        if not cache:
            cache.append(ORIGINAL_PYIN(*args, **kwargs))
        return cache[0]
    librosa.pyin = cached_pyin
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            row = base.extract(path)
            extra = supplement.extract(path)
        extra.pop('response_id')
        extra['jitter_frame_period_proxy'] = extra.pop('jitter_local')
        row.update(extra)
        row.update(response_id=str(path.relative_to(SOURCE)), participant_id=participant,
                   question_type=question, question_id=question,
                   recording_kind=kind, transcript_available=path.with_suffix('.txt').exists(),
                   audio_file=str(path.relative_to(SOURCE)))
        if not row['transcript_available']:
            for col in TEXT:
                row[col] = np.nan
        return row, sorted({str(w.message) for w in caught})
    finally:
        librosa.pyin = ORIGINAL_PYIN


def save(frame, name):
    frame.to_csv(OUT / name, index=False, encoding='utf-8-sig')


def aggregate(frame, group, features, name):
    values = frame.groupby(group)[features].agg(['count', 'mean', 'std', 'median', 'min', 'max'])
    values.columns = [f'{a}_{b}' for a, b in values.columns]
    save(values.reset_index(), name)


def bh(p):
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p)+1))[::-1])[::-1]
    result = np.empty(len(p)); result[order] = np.minimum(adjusted, 1)
    return result


def analyze(data):
    features = [c for c in data.columns if c not in META]
    answer = data[data.recording_kind == 'answer'].copy()
    normal = data[data.recording_kind == 'normal'].copy()
    save(data, 'all_audio_features.csv')
    save(answer, 'answer_features_120.csv')
    save(normal, 'normal_features_20.csv')
    aggregate(answer, 'participant_id', features, 'answers_by_participant.csv')
    aggregate(answer, 'question_id', features, 'answers_by_question.csv')
    aggregate(answer, 'participant_id', KEYS, 'key_features_by_participant.csv')
    aggregate(answer, 'question_id', KEYS, 'key_features_by_question.csv')
    effects = pd.DataFrame([dict(feature=c,
        participant_eta_squared=base.eta_squared(answer, c, 'participant_id'),
        question_eta_squared=base.eta_squared(answer, c, 'question_id'),
        valid_answers=int(answer[c].notna().sum())) for c in features])

    # Complete balanced repeated-measures design; no filling undefined features.
    counts = answer.groupby('participant_id').question_id.nunique()
    assert (counts == 6).all() and len(answer) == len(counts)*6
    ordered = answer.sort_values(['participant_id', 'question_id'])
    complete = [c for c in features if np.isfinite(ordered[c].to_numpy(float)).all()]
    x = ordered[complete].to_numpy(float).reshape(len(counts), 6, -1)
    x = x - x.mean(axis=1, keepdims=True)
    denom = np.sum(x*x, axis=(0, 1))
    observed = len(counts) * np.sum(x.mean(axis=0)**2, axis=0)
    greater = np.zeros(len(complete), dtype=int)
    rng = np.random.default_rng(20260911)
    for _ in range(1999):
        perm = np.argsort(rng.random((len(counts), 6)), axis=1)
        xp = np.take_along_axis(x, perm[:, :, None], axis=1)
        stat = len(counts) * np.sum(xp.mean(axis=0)**2, axis=0)
        greater += stat >= observed - 1e-12
    p = (greater + 1) / 2000
    repeated = pd.DataFrame({'feature': complete,
        'question_eta_squared_after_participant_centering': np.divide(observed, denom, out=np.zeros_like(denom), where=denom>0),
        'within_participant_permutation_p': p,
        'bh_fdr_q': bh(p)})
    effects = effects.merge(repeated, how='left', on='feature')
    save(effects.sort_values('question_eta_squared', ascending=False), 'group_effects.csv')
    quality = pd.DataFrame({'feature': features,
        'missing_answers': [int(answer[c].isna().sum()) for c in features],
        'missing_normal': [int(normal[c].isna().sum()) for c in features],
        'unique_answer_values': [answer[c].nunique() for c in features]})
    save(quality, 'feature_quality.csv')
    # Paired descriptive differences; normal recordings are not independent participants.
    means = answer.groupby('participant_id')[KEYS].mean()
    ref = normal.set_index('participant_id')[KEYS]
    paired = means.join(ref, lsuffix='_answer_mean', rsuffix='_normal')
    for c in KEYS:
        paired[c+'_difference'] = paired[c+'_answer_mean'] - paired[c+'_normal']
    save(paired.reset_index(), 'answer_normal_paired_differences.csv')
    summary = dict(answers=len(answer), normal=len(normal), participants=len(counts),
                   numeric_features=len(features), total_columns=len(data.columns),
                   duration_hours=float(data.duration_seconds.sum()/3600),
                   missing_answer_cells=int(answer[features].isna().sum().sum()),
                   missing_normal_cells=int(normal[features].isna().sum().sum()),
                   permutation_features=len(complete), fdr_below_005=int((repeated.bh_fdr_q < .05).sum()))
    (OUT/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--analyze-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        analyze(pd.read_csv(OUT/'all_audio_features.csv'))
        return
    files = sorted(p for p in SOURCE.rglob('*') if p.suffix.lower() in {'.wav', '.mp3', '.m4a', '.flac', '.ogg'})
    manifest = []
    for p in files:
        metadata(p)
        for q in [p, p.with_suffix('.txt')]:
            if q.exists():
                manifest.append(dict(path=str(q.relative_to(SOURCE)), bytes=q.stat().st_size,
                                     sha256=hashlib.file_digest(q.open('rb'), 'sha256').hexdigest()))
    rows, errors, notices = [], [], []
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(extract_one, str(p)): p for p in files}
        for i, future in enumerate(as_completed(futures), 1):
            p = futures[future]
            try:
                row, warn = future.result()
                rows.append(row)
                if warn: notices.append(dict(file=str(p.relative_to(SOURCE)), warnings=warn))
            except Exception as exc:
                errors.append(dict(file=str(p.relative_to(SOURCE)), error=repr(exc)))
            print(f'{i}/{len(files)} completed; errors={len(errors)}', flush=True)
    for entry in manifest:
        assert hashlib.file_digest((SOURCE/entry['path']).open('rb'), 'sha256').hexdigest() == entry['sha256']
    (OUT/'source_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    (OUT/'extraction_log.json').write_text(json.dumps(dict(errors=errors, warnings=notices), ensure_ascii=False, indent=2))
    data = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).sort_values('response_id')
    save(data, 'all_audio_features.csv')
    if errors:
        raise RuntimeError(f'{len(errors)} extraction failures; inspect extraction_log.json')
    assert len(data) == len(files) and data.response_id.is_unique
    analyze(data)


if __name__ == '__main__':
    main()
