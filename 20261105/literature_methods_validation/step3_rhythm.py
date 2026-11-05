"""Reuse the paper's Bark extractor; new low-dimensional summaries are our adaptation."""
from common import *
import ast,hashlib,urllib.request
from abc import ABC,abstractmethod
from scipy.signal import lfilter,filtfilt,welch,find_peaks,butter
from concurrent.futures import ProcessPoolExecutor
import librosa
O=OUT/'step3';O.mkdir(exist_ok=True)
VENDOR=O/'vendor';VENDOR.mkdir(exist_ok=True)
CHECK=O/'rhythm_cache';CHECK.mkdir(exist_ok=True)
COMMIT='ce7f65b6c96160f524194b4f82f1919819c9fec3'
BASE=f'https://raw.githubusercontent.com/AI-Unicamp/Speech-Feature-Extractor/{COMMIT}/'
NAMES=['rhythm_entropy','rhythm_power_2to8','envelope_derivative_rms','beat_interval_cv']
def extractor_class():
    source=(VENDOR/'feat_extractor.py').read_text()
    tree=ast.parse(source)
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ['EnvelopeExtractor','BarkEnvelopeExtractor']]
    assert len(classes)==2
    scope=dict(np=np,ABC=ABC,abstractmethod=abstractmethod,lfilter=lfilter,filtfilt=filtfilt)
    exec(compile(ast.Module(body=classes,type_ignores=[]),'official_bark_classes','exec'),scope)
    return scope['BarkEnvelopeExtractor']
def job(args):
    idx,path,sha=args;checkpoint=CHECK/f'R{idx:03d}.json'
    if checkpoint.exists():
        record=json.loads(checkpoint.read_text());assert record['audio_sha256']==sha
        assert a.m.sha256(Path(path))==sha, 'Original audio changed'
        return record
    assert a.m.sha256(Path(path))==sha
    y,_=librosa.load(path,sr=16000,mono=True);db=a.r.G['db'][idx];c=a.WIN
    threshold=max(np.percentile(db,10)+c['alpha']*(np.percentile(db,90)-np.percentile(db,10)),db.max()-c['cap_db'])+c['shift_db']
    mask=db>threshold
    for s,t in a.m.spans(mask):
        if t-s<round(c['min_speech_seconds']/.01):mask[s:t]=False
    for s,t in a.m.spans(~mask):
        if s>0 and t<len(mask) and t-s<round(c['gap_seconds']/.01):mask[s:t]=True
    runs=a.m.spans(mask);start=runs[0][0]*.01;end=min(len(y)/16000,runs[-1][1]*.01)
    yy=y[int(start*16000):int(end*16000)]
    record=dict(recording=idx,audio_sha256=sha,analysis_start=start,analysis_end=end,analysis_duration=end-start)
    try:
        env=extractor_class()(16000,1000).extract(yy)
        env=filtfilt(*butter(2,10/(1000/2),btype='low'),env)
        std=env.std()
        if std<1e-12:raise ValueError('constant envelope')
        env=(env-env.mean())/std;der=np.gradient(env)*1000
        f,power=welch(env,fs=1000,nperseg=min(8000,len(env)))
        use=(f>=.5)&(f<=10);pp=power[use];pp=pp/max(pp.sum(),1e-30)
        entropy=float(-(pp*np.log(np.maximum(pp,1e-30))).sum()/np.log(len(pp))) if len(pp)>1 else np.nan
        fraction=float(power[(f>=2)&(f<=8)].sum()/max(power[use].sum(),1e-30))
        normalized=der/max(abs(der).max(),1e-30)
        peaks,_=find_peaks(normalized,prominence=.15,distance=80)
        peaks=peaks[normalized[peaks]>0];interval=np.diff(peaks)/1000
        record.update(status='ok',rhythm_entropy=entropy,rhythm_power_2to8=fraction,
            envelope_derivative_rms=float(np.sqrt(np.mean(der**2))),
            beat_interval_cv=float(interval.std()/interval.mean()) if len(interval)>=2 else None,
            detected_beats=len(peaks))
    except Exception as ex:record.update(status='error',error=repr(ex),**{n:None for n in NAMES})
    assert a.m.sha256(Path(path))==sha
    dump(record,checkpoint);return record
def main():
    for local,remote in [('feat_extractor.py','src/feat_extractor.py'),('LICENSE','LICENSE')]:
        path=VENDOR/local
        if not path.exists():path.write_bytes(urllib.request.urlopen(BASE+remote,timeout=30).read())
    provenance=dict(url=BASE+'src/feat_extractor.py',commit=COMMIT,
        license='upstream GPL version 2; full original license retained in vendor/LICENSE',
        sha256=hashlib.sha256((VENDOR/'feat_extractor.py').read_bytes()).hexdigest(),
        reused='Only reviewed EnvelopeExtractor and BarkEnvelopeExtractor classes executed; no changes to vendor code',
        adaptation='lowpass10Hz; normalize envelope; Welch .5-10Hz entropy, 2-8Hz power fraction; derivative RMS and beat interval CV. NOT the paper CNN',
        units=dict(rhythm_entropy='unitless [0,1]',rhythm_power_2to8='fraction',envelope_derivative_rms='1/s after unit-variance scaling',beat_interval_cv='unitless'),
        window='first-to-last existing winning VAD activity; internal signal not binarized; boundary still VAD-dependent',
        missing='fewer than three derivative peaks -> beat CV missing; extractor failure -> all four missing; never drop participant')
    dump(provenance,O/'rhythm_protocol.json');a.r.init()
    q=pd.read_csv(a.r.OUT/'source_hashes_private.csv');records=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for k,result in enumerate(pool.map(job,[(int(r.recording),r.path,r.sha256) for r in q.itertuples()]),1):
            records.append(result)
            if k%10==0 or k==len(q):log(f'rhythm {k}/{len(q)}');save(records,O/'recording_rhythm_features.csv')
    d=pd.DataFrame(records).set_index('recording');mp=pd.read_csv(a.r.OUT/'recording_map.csv')
    ans=mp[['participant_id','question_id']].copy()
    for f in NAMES:ans[f]=d.loc[mp.answer,f].to_numpy()
    save(ans,O/'answer_rhythm_features.csv');log('RHYTHM DONE')
if __name__=='__main__':main()
