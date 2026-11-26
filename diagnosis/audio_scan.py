"""Read-only audio inventory, MFCC/no-speech controls and duplicate screening."""
from pathlib import Path
import hashlib
from itertools import combinations

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.fft import dct
from scipy.signal import correlate, resample_poly
from sklearn.neighbors import NearestNeighbors


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def scan(root, data, out):
    source = root / '20261028/extended_vad_search/source_hashes_private.csv'
    ref = pd.read_csv(source).sort_values('recording')
    raw_paths = [Path(p) for p in ref.path]
    assert len(set(raw_paths)) == 196 and all(p.resolve().is_relative_to(root) for p in raw_paths)
    tab, vectors, quiet_vectors, pcm_hashes, wavs, bands = [], [], [], [], [], []
    r = data.feature_adapter
    masks, rms_errors = [], []
    filterbank = librosa.filters.mel(sr=16000, n_fft=512, n_mels=40)
    for i, p in enumerate(raw_paths):
        info = sf.info(p)
        y, _ = librosa.load(p, sr=16000, mono=True)
        rms = librosa.feature.rms(y=y, frame_length=512, hop_length=160)[0]
        db = 20 * np.log10(rms + 1e-10)
        archived = data.g['db'][i]
        assert len(db) == len(archived), (i, len(db), len(archived))
        rms_errors.append(float(np.max(abs(db-archived))))
        threshold = max(np.percentile(db,10)+.425*np.ptp(np.percentile(db,[10,90])), db.max()-25)+1
        mask = db > threshold
        for s, e in r.m.spans(mask):
            if e-s < 8:
                mask[s:e] = False
        for s, e in r.m.spans(~mask):
            if s > 0 and e < len(mask) and e-s < 20:
                mask[s:e] = True
        masks.append(mask)
        # Only 32-ms frames wholly inside a contiguous non-active run of >= 0.2s.
        quiet = np.concatenate([np.arange(s+2,e-2) for s,e in r.m.spans(~mask) if e-s>=20] or [np.array([], int)])
        mel = librosa.power_to_db(filterbank @ (abs(librosa.stft(y,n_fft=512,hop_length=160))**2), top_db=None)
        coeff = dct(mel, axis=0, norm='ortho')[:13]
        def stats(x):
            return np.r_[x.mean(axis=1), x.std(axis=1)]
        vectors.append(stats(coeff))
        quiet_vectors.append(stats(coeff[:,quiet]) if len(quiet) else np.full(26,np.nan))
        pcm_hashes.append(hashlib.sha256(np.rint(y*32768).astype('<i4').tobytes()).hexdigest())
        wavs.append(resample_poly(y,1,8).astype('float32'))  # 2-kHz waveform for duplicate confirmation
        # 2-second spectral patch descriptor sampled at 20 Hz (robust to global gain).
        bands.append(mel.reshape(5,8,-1).mean(1)[:,::5].T.copy())
        digest = sha(p)
        tab.append(dict(recording=i,file=p.relative_to(root).as_posix(),sha256=digest,pcm16k_sha256=pcm_hashes[-1],
                        matches_source_hash=digest==ref.iloc[i].sha256,sample_rate=info.samplerate,channels=info.channels,
                        subtype=info.subtype,duration_s=info.duration,peak_dbfs=20*np.log10(max(abs(y).max(),1e-10)),
                        rms_dbfs=20*np.log10(max(np.sqrt(np.mean(y*y)),1e-10)),
                        clipping_fraction=float(np.mean(abs(y)>=.999)),
                        vad_active_s=mask.sum()*.01,non_activity_fraction=1-mask.mean(),quiet_selected_frames=len(quiet),
                        level_contrast_db=(np.median(db[mask])-np.median(db[quiet])) if len(quiet) and mask.any() else np.nan))
    inv = pd.DataFrame(tab)
    mapping = pd.read_csv(source.with_name('recording_map.csv'))
    people = dict(zip(data.ids,data.cohort))
    meta = {}
    for row in mapping.itertuples(index=False):
        meta[row.answer]=(row.participant_id,people[row.participant_id],row.question_id,'answer')
        meta.setdefault(row.baseline,(row.participant_id,people[row.participant_id],'','baseline'))
    for j,k in enumerate(('participant_id','cohort','question_id','kind')):
        inv[k]=[meta[i][j] for i in inv.recording]
    inv.to_csv(out/'audio_inventory.csv',index=False)
    vv = np.array(vectors); qq = np.array(quiet_vectors)
    pd.DataFrame(np.c_[inv.recording,vv,qq],columns=['recording']+[f'mfcc_{i}' for i in range(26)]+[f'quiet_mfcc_{i}' for i in range(26)]).to_csv(out/'mfcc_recordings.csv',index=False)
    # Candidate generation from the closest gain-centred spectral patches, not an exhaustive proof.
    # The limited positive control applies a gain and boundary trim to an actual recording in memory.
    longest = int(inv.duration_s.idxmax()); synth = len(wavs)
    wavs.append(wavs[longest][700:-1000]*.70)
    bands.append(bands[longest][7:-10]+20*np.log10(.70))
    desc, owner = [], []
    for i,z in enumerate(bands):
        for s in range(0,len(z)-39,5):
            w=z[s:s+40].reshape(8,5,5).mean(1).ravel()
            w=w-w.mean()
            if np.linalg.norm(w) > 1e-6:
                desc.append(w/np.linalg.norm(w));owner.append(i)
    owner=np.asarray(owner)
    distances, neighbors=NearestNeighbors(n_neighbors=8,algorithm='brute',metric='euclidean',n_jobs=1).fit(desc).kneighbors(desc)
    candidates={}
    for j in range(len(desc)):
        for dist,k in zip(distances[j],neighbors[j]):
            a,b=sorted((int(owner[j]),int(owner[k])))
            if a!=b and dist<=.35:
                candidates[a,b]=min(float(dist),candidates.get((a,b),float('inf')))
    def waveform(a,b):
        if len(a)<len(b):a,b=b,a
        b=b-b.mean()
        if len(b)<4000 or np.linalg.norm(b)==0:return np.nan
        n=len(b); ds=200  # Allows 100ms non-overlap at each boundary, handles cuts/offsets.
        a=np.pad(a,(ds,ds))
        xy=correlate(a,b,mode='valid',method='fft')
        def moving(z):
            c=np.r_[0,np.cumsum(z,dtype='float64')];return c[n:]-c[:-n]
        power=np.maximum(moving(a*a)-moving(a)**2/n,0)
        corr=np.divide(abs(xy),np.sqrt(power)*np.linalg.norm(b),out=np.zeros_like(power),where=power>1e-12)
        return float(min(1,corr.max()))
    exact=[]
    for a,b in combinations(range(196),2):
        byte=inv.sha256.iloc[a]==inv.sha256.iloc[b];pcm=pcm_hashes[a]==pcm_hashes[b]
        if byte or pcm:
            exact.append(dict(a=a,b=b,same_original_bytes=byte,same_mono_pcm16k=pcm,
                              different_participants=meta[a][0]!=meta[b][0]))
    pd.DataFrame(exact,columns=['a','b','same_original_bytes','same_mono_pcm16k','different_participants']).to_csv(out/'duplicate_exact.csv',index=False)
    near=[]
    for (a,b),dist in sorted(candidates.items()):
        c=waveform(wavs[a],wavs[b]);control=b==synth
        near.append(dict(a=a,b=b,patch_distance=dist,waveform_abs_r=c,flag=c>=.95,
                         synthetic_control=control,different_participants=not control and meta[a][0]!=meta[b][0]))
    nd=pd.DataFrame(near,columns=['a','b','patch_distance','waveform_abs_r','flag','synthetic_control','different_participants'])
    nd.to_csv(out/'duplicate_near_screen.csv',index=False)
    ctrl=nd[(nd.a==longest)&(nd.b==synth)]
    status=dict(n_audio=len(inv),n_matches_saved_source=int(inv.matches_source_hash.sum()),max_cached_rms_error=float(max(rms_errors)),
                n_exact_pairs=len(exact),n_exact_cross_people=sum(z['different_participants'] for z in exact),
                candidate_pairs=int((~nd.synthetic_control).sum()),n_near_flags=int((nd.flag & ~nd.synthetic_control).sum()),
                near_control_detected=bool(len(ctrl) and ctrl.flag.iloc[0]),n_without_quiet=int(inv.quiet_selected_frames.eq(0).sum()))
    return inv, vv, qq, status
