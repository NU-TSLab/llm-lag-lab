"""Paired technical/plain language experiment; local audio and fixed VAD only."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
from itertools import product
from pathlib import Path
import csv
import importlib.util
import json
import re

import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import soundfile as sf

HERE = Path(__file__).resolve().parent
IN = HERE.parent
ROOT = IN.parent
SEED = 20261215
MAIN = dict(alpha=.425, cap_db=25., shift_db=1., gap_seconds=.20, min_speech_seconds=.08)
CORE = ('onset', 'run_mean', 'ratio')
EXTRAS = ('pause_mean', 'pause_max', 'long_pauses_per_min', 'active_seconds', 'whole_ratio', 'duration')
ALL = CORE + EXTRAS
LABEL = dict(onset='発声待ち時間（秒）', run_mean='平均連続発話時間（秒）', ratio='内部発話割合（%）',
             pause_mean='内部ポーズ平均（秒）', pause_max='最長内部ポーズ（秒）',
             long_pauses_per_min='0.5秒以上のポーズ数（内部1分あたり）',
             active_seconds='発話時間の合計（秒）', whole_ratio='録音全体の発話割合（%）', duration='録音長（秒）')
# The codebase has two distinct uses of "pause rate"; here 0.50 s is inclusive.
VAD_CASES = {'main': MAIN}
for key, vals in {'shift_db': (0., 2.), 'gap_seconds': (.15, .25), 'min_speech_seconds': (.06, .10)}.items():
    for value in vals:
        VAD_CASES[f'{key}_{value:g}'] = dict(MAIN, **{key: value})


def change_runs(mask):
    ch = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(ch == 1), np.flatnonzero(ch == -1)))


def file_sha(p):
    with p.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def sources():
    expected = {'easy': 1, 'difficult': 2}
    out = []
    for condition, prefix in expected.items():
        for p in sorted((IN / condition).iterdir()):
            if p.suffix.lower() != '.wav':
                continue
            match = re.fullmatch(r'(.+)_q(\d+)[-_](\d+)\.wav', p.name, re.IGNORECASE)
            if not match or int(match[2]) != prefix:
                raise ValueError(f'Unexpected input name: {p}')
            out.append((match[1], condition, int(match[3]), p))
    alias = {x: f'C{i:02d}' for i, x in enumerate(sorted({r[0] for r in out}), 1)}
    rows = [dict(id=alias[name], condition=c, slot=s, file=p) for name, c, s, p in out]
    counts = pd.DataFrame(rows)
    assert not counts.duplicated(['id', 'condition', 'slot']).any()
    assert counts.groupby(['id', 'condition']).slot.agg(set).eq(set(range(1, 8))).all()
    assert counts.groupby('id').condition.nunique().eq(2).all()
    return rows


def raw_meta(p):
    i = sf.info(p)
    samples, sr = sf.read(p, dtype='float64', always_2d=True)
    assert i.frames == len(samples) and i.samplerate == sr and np.isfinite(samples).all()
    rms = float(np.sqrt(np.mean(samples ** 2)))
    return dict(sample_rate=sr, channels=i.channels, subtype=i.subtype, frames=i.frames, duration=i.duration,
                rms_dbfs=20 * np.log10(rms + 1e-10), peak_dbfs=20 * np.log10(np.max(np.abs(samples)) + 1e-10),
                saturation_n=int(np.sum(np.abs(samples) >= .99995)),
                sha256=file_sha(p),
                decoded_sha256=sha256(f'{sr}:{i.channels}:'.encode() + samples.tobytes()).hexdigest())


def vad(db, settings, duration):
    lo, hi = np.percentile(db,[10,90])
    threshold = max(lo + settings['alpha'] * (hi - lo), db.max() - settings['cap_db']) + settings['shift_db']
    mask = db > threshold
    for s, e in change_runs(mask):
        if e - s < round(settings['min_speech_seconds'] / .01):
            mask[s:e] = False
    for s, e in change_runs(~mask):
        if s > 0 and e < len(mask) and e - s < round(settings['gap_seconds'] / .01):
            mask[s:e] = True
    runs = change_runs(mask)
    if not runs:
        return dict(duration=duration, threshold_db=threshold, runs=0, active_seconds=0., whole_ratio=0.)
    first, last = runs[0][0], runs[-1][1]
    ngaps = np.array([e - s for s, e in change_runs(~mask) if s > first and e < last])
    gaps = ngaps * .01
    lengths = np.array([(e - s) * .01 for s, e in runs])
    activity = float(lengths.sum())
    span = (last - first) * .01
    return dict(onset=first*.01, run_mean=float(lengths.mean()), ratio=1-gaps.sum()/span,
                pause_mean=float(gaps.mean()) if len(gaps) else 0., pause_max=float(gaps.max()) if len(gaps) else 0.,
                long_pauses_per_min=float(np.sum(ngaps >= 50) * 60 / span),
                active_seconds=activity, whole_ratio=min(1., activity/duration),
                duration=duration, threshold_db=threshold, runs=len(runs),
                speech_span_seconds=span, first_run_seconds=float(lengths[0]),
                last_activity_seconds=min(last*.01,duration))


def verify_reference(db, observed):
    p = ROOT/'20261029/six_step_diagnostics/analyze.py'
    spec = importlib.util.spec_from_file_location('frozen_vad', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.WIN == MAIN
    keep = observed[list(CORE)].notna().all(axis=1).to_numpy()
    keep_db = [r for r,ok in zip(db,keep) if ok]
    m.r.G.update(db=keep_db,qlo=np.array([np.percentile(x,10) for x in keep_db]),
                 qhi=np.array([np.percentile(x,90) for x in keep_db]),
                 peaks=np.array([x.max() for x in keep_db]))
    orig,_ = m.r.features(m.WIN)
    error = float(np.max(np.abs(orig-observed.loc[keep,list(CORE)].to_numpy())))
    assert error < 1e-12, error
    return dict(n=int(keep.sum()), max_abs_error=error)


def pair_features(frame):
    return frame.pivot(index=['id','slot'],columns='condition',values=list(ALL))


def paired_means(pair, feature):
    both = pair[feature][['easy','difficult']].dropna()
    gp = both.groupby('id',sort=True)
    return gp.mean().assign(n_slots=gp.size())


def exact_sign_p(d):
    signs = np.array(list(product((1,-1), repeat=len(d))), dtype=np.int8)
    obs = abs(np.sum(d))
    return float(np.mean(np.abs(signs @ d) >= obs-1e-12*max(1.,obs)))


def bh(p_values):
    p_values = np.asarray(p_values, float)
    sort = np.argsort(p_values)
    sorted_q = np.minimum.accumulate((p_values[sort]*len(sort)/np.arange(1,len(sort)+1))[::-1])[::-1]
    result = np.empty_like(p_values)
    result[sort] = np.minimum(sorted_q,1)
    return result


def stat_rows(pair, seed):
    records=[]
    for feature in ALL:
        rows = paired_means(pair,feature)
        d = (rows.difficult-rows.easy).to_numpy()
        rng = np.random.default_rng(seed)
        interval = np.quantile(d[rng.integers(len(d),size=(10000,len(d)))].mean(1),[.025,.975])
        plus, minus = int(sum(d>1e-12)), int(sum(d< -1e-12))
        leave_person = (d.sum()-d)/(len(d)-1)
        leave_slot = []
        slots = pair.index.get_level_values('slot')
        for slot in sorted(slots.unique()):
            dropped = paired_means(pair.loc[slots!=slot],feature)
            leave_slot.append((dropped.difficult-dropped.easy).mean())
        records.append(dict(feature=feature,family='primary' if feature in CORE else 'exploratory',
              n_people=len(rows),n_paired_answers=int(rows.n_slots.sum()),
              easy_mean=rows.easy.mean(),difficult_mean=rows.difficult.mean(),delta_mean=d.mean(),
              delta_median=np.median(d),ci_low=interval[0],ci_high=interval[1],
              n_positive=plus,n_negative=minus,n_tie=int(len(d)-plus-minus),
              p_sign_flip=exact_sign_p(d),
              p_sign=binomtest(plus,plus+minus).pvalue if plus+minus else 1.,
              omit_person_min=leave_person.min(),omit_person_max=leave_person.max(),
              omit_slot_min=min(leave_slot),omit_slot_max=max(leave_slot)))
    frame = pd.DataFrame(records)
    frame['q_sign_flip'] = frame.groupby('family',sort=False).p_sign_flip.transform(bh)
    return frame


def plots(out, stats, pair):
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    fig, axes = plt.subplots(1,3,figsize=(12,4.6))
    fig.suptitle('表現の違いによる音声3特徴の変化',fontsize=17)
    for ax,f in zip(axes,CORE):
        q = paired_means(pair,f)
        v=q[['easy','difficult']].to_numpy()*(100 if f=='ratio' else 1)
        for easy, diff in v:
            ax.plot([0,1],[easy,diff],'-o',lw=1.1,ms=3.5,alpha=.4,c='#226583')
        ax.plot([0,1],v.mean(0),'-D',color='#bc492c',lw=2.7,ms=6,label='全員の平均')
        ax.set(ylabel=LABEL[f],xticks=[0,1],xticklabels=['平易','専門'],xlim=(-.20,1.20))
        ax.grid(axis='y',alpha=.24)
        ax.spines[['right','top']].set_visible(False)
    axes[-1].legend(loc='best',fontsize=9)
    fig.text(.5,.012,'細線：同じ話者の条件別平均（各7回答）｜単位は話者｜得点との相関を示す図ではない',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.07,1,.91))
    fig.savefig(out/'現行3特徴_話者別の対応比較.png',dpi=220)
    plt.close(fig)


def main(out):
    if out.parent.resolve()!=HERE or out.exists():
        raise ValueError('Pass a new, direct output subdirectory of analysis_output.')
    out.mkdir(mode=0o700)
    entries=sources()
    formats=[]
    values={tag:[] for tag in VAD_CASES}
    db=[]
    private=[]
    for r in entries:
        k = {x:r[x] for x in ('id','condition','slot')}
        p = r['file']
        meta=raw_meta(p)
        formats.append(k|meta)
        private.append(k|dict(source=str(p.relative_to(IN))))
        y,sr=librosa.load(p,sr=16000,mono=True)
        assert sr==16000 and len(y)>=512
        energy=20*np.log10(librosa.feature.rms(y=y,frame_length=512,hop_length=160,center=True)[0]+1e-10)
        db.append(energy)
        for tag, cfg in VAD_CASES.items():
            values[tag].append(k|vad(energy,cfg,meta['duration']))
    configs={tag:pd.DataFrame(rows) for tag,rows in values.items()}
    for v in configs.values():
        for f in ALL:
            if f not in v:
                v[f]=np.nan
    checks=verify_reference(db,configs['main'])
    stats = []
    for tag,v in configs.items():
        stats.append(stat_rows(pair_features(v),SEED).assign(setting=tag))
    stats=pd.concat(stats,ignore_index=True)
    primary=configs['main']
    pair=pair_features(primary)
    main_rows=stats.loc[stats.setting=='main'].copy()
    participant=[]
    slot_rows=[]
    for f in ALL:
        z=paired_means(pair,f)
        participant.append(z.assign(delta=z.difficult-z.easy,feature=f).reset_index())
        slopes=pair[f].difficult-pair[f].easy
        slot_rows.append(slopes.groupby('slot').agg(n_people='count',delta_mean='mean',delta_median='median')
                         .assign(feature=f).reset_index())
    formal=pd.DataFrame(formats)
    historical=ROOT/'analysis/20261210_lopo32/score_audio_correlations/correlation_coefficients.csv'
    prior=pd.read_csv(historical).query("scope=='all32' and scoring=='uniform'")[['audio_processing','feature','spearman_rho']]
    previous={}
    for tag,p in [('old_28',ROOT/'20261028/extended_vad_search/source_hashes_private.csv'),
                  ('added_4',ROOT/'analysis/20261210_lopo32/private/source_manifest.csv')]:
        with p.open(encoding='utf-8-sig',newline='') as handle:
            hashes={row['sha256'] for row in csv.DictReader(handle)}
        previous[tag]=int(formal.sha256.isin(hashes).sum())
    products={
        '特徴_回答別.csv':primary, '現行条件_集計.csv':main_rows, 'VAD感度_集計.csv':stats,
        '特徴_話者別対応差.csv':pd.concat(participant,ignore_index=True), '回答番号別_参考.csv':pd.concat(slot_rows,ignore_index=True),
        '原音_品質点検.csv':formal, '過去32名_得点相関参照.csv':prior, '音声ファイル対応_取扱注意.csv':pd.DataFrame(private),
    }
    for name, table in products.items():
        table.to_csv(out/name,index=False,encoding='utf-8-sig')
    audit=dict(n_files=len(entries),n_people=formal.id.nunique(),n_complete_silence=int((formal.peak_dbfs<=-190).sum()),
               n_no_vad_activity={tag:int(v.runs.eq(0).sum()) for tag,v in configs.items()},
               n_saturation_files=int(formal.saturation_n.gt(0).sum()),
               n_byte_duplicate_files=int(formal.sha256.duplicated(False).sum()),
               n_pcm_duplicate_files=int(formal.decoded_sha256.duplicated(False).sum()),
               legacy_manifest_byte_matches=previous,frozen_vad_reproduction=checks,
               settings=VAD_CASES,seed=SEED,n_bootstrap=10000,n_main_sign_permutations=2**int(formal.id.nunique()))
    (out/'品質と再現性.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    plots(out,main_rows,pair)
    print(json.dumps(audit,ensure_ascii=False))
    print(main_rows[['feature','easy_mean','difficult_mean','delta_mean','ci_low','ci_high','n_positive','n_negative',
                     'p_sign_flip','q_sign_flip']].round(4).to_string(index=False))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'results')
    main(parser.parse_args().out)
