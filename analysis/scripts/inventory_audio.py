"""Read-only corpus inventory. Only output files explicitly named under analysis/ are written."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import math
import os
from pathlib import Path
import re
import struct
import subprocess

import imageio_ffmpeg
import numpy as np
import pandas as pd
from scipy.signal import correlate, resample_poly
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT/'analysis/data_inventory'
EXT = 'wav wave mp3 flac m4a m4b ogg opus aac aif aiff aifc wma amr caf au aac mp4 mov webm oga ac3'.split()
PRIV_MAN = '20261022/onset_fluency_validation/private/source_manifest.csv'
PILOT_MAN = '20261203/new_question_pilot/features/private/manifest.csv'


def audio_paths(root):
    args=['rg','--files','--hidden','--no-ignore','-0']
    for x in ('.git','site-packages','node_modules','vendor_packages','__pycache__'):
        args+=['-g',f'!**/{x}/**']
    for ext in EXT: args+=['-g', '*.'+''.join(f'[{c.lower()}{c.upper()}]' if c.isalpha() else c for c in ext)]
    return sorted(root/os.fsdecode(x) for x in subprocess.check_output(args,cwd=root).split(b'\0') if x)


def role(path):
    if path.startswith('audio_inputs/新規/'):
        return '新版2名', '通常会話' if '/normal/' in path else '口頭回答'
    if path.startswith('audio_inputs/'):
        return '旧20名', '通常会話' if '/normal/' in path else '口頭回答'
    if '/comprehension_models/input_audio/' in path:
        return '追加8名', '通常会話' if '/baseline/' in path else '口頭回答'
    if path.startswith('20261013/audiofile/'):
        name=Path(path).stem.lower()
        return '知識条件実験', ('読み上げ' if 'readvoice' in name else '自由発話' if 'freevoice' in name else '口頭回答')
    if path.startswith('20261013/continuous_speech_verification/'):
        return '知識条件・監査切片','切片'
    if path.startswith('20261107/vad_listening_audit/'):
        return 'VAD聴取確認用切片','切片'
    if path.startswith(('diagnosis/middle_error_cases/','20261124/persistent_error_cases/')):
        return '誤分類確認用コピー','確認コピー'
    if path.startswith('20260831/ascoe_stage12/'):
        return '外部ASCOE','外部回答'
    if path.startswith('20260803/article/'):
        return '別用途article','別用途'
    if path.startswith('oc-mujinka/'):
        return 'アプリ資産','アプリ資産'
    return '用途未分類','未分類'


def class_lookup(root):
    man=pd.read_csv(root/PRIV_MAN,keep_default_na=False)
    labels={}
    for path in [root/'score.csv', root/'20261019/comprehension_models/input_audio/score.csv']:
        for encoding in ('utf-8-sig','cp932'):
            try: table=pd.read_csv(path,encoding=encoding);break
            except UnicodeDecodeError: continue
        else: raise ValueError(path)
        for pid,score,label in table.iloc[:,:3].itertuples(index=False,name=None): labels[str(pid).strip()]=(float(score),str(label).strip())
    ids=pd.read_json(root/'20261022/onset_fluency_validation/private/id_map.json',typ='series').to_dict()
    info={}
    for r in man.itertuples():
        points,label=labels.get(r.participant_id,(None,'')); pid=ids.get(r.participant_id,'')
        for path,q in [(r.answer_audio,r.question_id),(r.normal_audio,'normal')]:
            rel=str(Path(path).resolve().relative_to(root)); record=(pid,q,points,label); assert info.setdefault(rel,record)==record
    pilot=pd.read_csv(root/PILOT_MAN)
    points=dict(pd.read_csv(root/'20261203/new_question_pilot/paper_oral_evaluation/被験者別_段階得点.csv')[['participant','paper_score_100']].itertuples(index=False,name=None))
    for r in pilot.itertuples(): info[str(Path(r.path).resolve().relative_to(root))]=(r.pilot_id,r.question_id,points.get(r.pilot_id), '')
    return info


def wave_tags(path):
    tags=[]
    with path.open('rb') as f:
        first=f.read(12)
        if first[:4] not in (b'RIFF',b'RIFX') or first[8:12]!=b'WAVE': return []
        byteorder='little' if first[:4]==b'RIFF' else 'big'
        while True:
            h=f.read(8)
            if len(h)<8:break
            n=int.from_bytes(h[4:],byteorder); pos=f.tell(); code=h[:4]
            if code in (b'bext',b'iXML',b'axml',b'ID3 ',b'id3 '): tags.append(code.decode().strip())
            if code==b'LIST' and n>=4 and f.read(4)==b'INFO':
                while f.tell()+8<=pos+n:
                    item=f.read(8); k=int.from_bytes(item[4:],byteorder)
                    if len(item)<8 or f.tell()+k>pos+n:break
                    tags.append('INFO:'+item[:4].decode('ascii','replace'))
                    f.seek(k+k%2,1)
            f.seek(pos+n+n%2)
    return sorted(set(tags))


def decode(path):
    try:
        with sf.SoundFile(path) as f:
            sr,ch,frames,fmt,sub=f.samplerate,f.channels,f.frames,f.format,f.subtype
            x=f.read(dtype='float32',always_2d=True)
        return x,sr,ch,frames,fmt,sub,'libsndfile',''
    except (RuntimeError,OSError) as first:
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-hide_banner','-i',str(path),'-map','0:a:0','-c:a','pcm_f32le','-f','f32le','pipe:1']
        p=subprocess.run(cmd,capture_output=True,timeout=100)
        err=p.stderr.decode(errors='replace'); stream=next((s for s in err.splitlines() if 'Audio:' in s),'')
        m=re.search(r'Audio:\s+([^,]+),\s*(\d+) Hz,\s*(mono|stereo|\d+ channels|\d\.\d(?:\([^)]*\))?)',stream)
        if p.returncode or not m: raise RuntimeError(f'{type(first).__name__}; FFmpeg return code {p.returncode}; input stream parsed={bool(m)}') from first
        codec,sr,c=m.groups(); ch={'mono':1,'stereo':2}.get(c)
        if ch is None: ch=int(c.split()[0]) if 'channels' in c else sum(map(int,c.split('(')[0].split('.')))
        x=np.frombuffer(p.stdout,dtype='<f4').reshape(-1,ch)
        meta='creation_time' if re.search(r'^\s*creation_time\s*:\s*\S',err,re.MULTILINE) else ''
        return x,int(sr),ch,None,path.suffix[1:].upper(),codec,'FFmpeg (local)',meta


def scan(task):
    path,root,mapping=task
    rel=str(path.relative_to(root)); corpus,kind=role(rel)
    pid,q,points,label=mapping.get(rel,('','',None,''))
    b=dict(path=rel,corpus=corpus,role=kind,participant_id=pid,question_id=q,score=points,label=label,
           extension=path.suffix[1:].lower(),bytes=path.stat().st_size,status='ok',error='')
    try:
        with path.open('rb') as f:b['sha256']=file_digest(f,'sha256').hexdigest()
        x,sr,ch,header,fmt,sub,decoder,embedded=decode(path)
        n=len(x); b.update(samplerate_hz=sr,channels=ch,advertised_frames=header,decoded_frames=n,seconds=n/sr,
                         container=fmt,subtype=sub,decoder=decoder,embedded_tags=';'.join(wave_tags(path)) if fmt.startswith('WAV') else embedded)
        match=re.fullmatch(r'PCM_([SU]?)(\d+)',sub); bits=int(match[2]) if match else 32 if sub=='FLOAT' else 64 if sub=='DOUBLE' else None
        kind_clip='整数PCMレール' if match else '復号時フルスケール、原録音の飽和は不明'
        b.update(bit_depth=bits,clip_definition=kind_clip)
        if n==0: b['status']='zero_length'; return b,None
        if not np.isfinite(x).all(): b['status']='nonfinite'; return b,None
        b['decoded_sha256']=sha256(struct.pack('<II',sr,ch)+np.asarray(x,dtype='<f4').tobytes()).hexdigest()
        sq=np.square(x,dtype=np.float64); rms=float(np.sqrt(sq.mean())); peak=float(np.max(np.abs(x)))
        full=2**(1-bits) if match else 0.; clip=(x<=-1)|(x>=1-full)
        width=max(1,round(.020*sr)); stop=(n//width)*width
        sums=sq[:stop].reshape(-1,width,ch).mean(axis=1).max(axis=1)
        weights=np.full(len(sums),width)
        if n>stop: sums=np.r_[sums,sq[stop:].mean(axis=0).max()]; weights=np.r_[weights,n-stop]
        silent=sums<=1e-5
        b.update(rms=rms, rms_dbfs=(20*np.log10(rms) if rms else -np.inf), peak=peak,
           silence_ratio=float(weights[silent].sum()/n), clipping_ratio=float(clip.mean()), any_clip=bool(clip.any()),
           run3_clip=bool((clip[2:] & clip[1:-1] & clip[:-2]).any()), digital_zero=not bool(peak),
           absolute_short=n/sr<1.,absolute_long=n/sr>120.)
        # Leave headers untouched; mono 4 kHz is only a temporary matching representation.
        div=math.gcd(sr,4000); mono=resample_poly(x.mean(axis=1),4000//div,sr//div).astype('float32')
        if header is not None and header!=n: b['frame_count_mismatch']=True
        return b,mono
    except Exception as e:
        b.update(status='unreadable',error=str(e)); return b,None


def anchors(x):
    size=2000
    if len(x)<3600:return []
    out=[]
    for fr in (.18,.5,.82):
        c=round(len(x)*fr); options=[]
        for off in (-800,-400,0,400,800):
            p=max(0,min(len(x)-size,c+off-size//2)); seg=x[p:p+size].copy(); seg-=seg.mean(); norm=float(np.linalg.norm(seg))
            if norm>1e-2: options.append((norm,p,seg))
        if options: norm,p,seg=max(options,key=lambda z:z[0]);out.append((p,seg/norm))
    return out


def near_dups(rows, data):
    reps=sorted({r['decoded_sha256']:i for i,r in reversed(list(enumerate(rows))) if data[i] is not None}.values(),key=lambda i:len(data[i]))
    count=0; out=[]; rec={i:anchors(data[i]) for i in reps}
    for k,i in enumerate(reps):
        a=data[i]; n=len(a); template=rec[i]
        if len(template)!=3:continue
        for j in reps[k+1:]:
            b=data[j]; m=len(b)
            if m-n>max(2000,.02*n):break
            count+=1; found=[]
            for p,z in template:
                start=max(0,p-1800); end=min(m,p+len(z)+1800); t=b[start:end].astype(np.float64)
                if len(t)<len(z):break
                n0=len(z); su=np.r_[0.,np.cumsum(t)]; sq=np.r_[0.,np.cumsum(t*t)]
                norm=np.sqrt(np.maximum(1e-14,sq[n0:]-sq[:-n0]-(su[n0:]-su[:-n0])**2/n0))
                v=correlate(t,z,mode='valid',method='fft')/norm; best=int(abs(v).argmax()); score=float(v[best])
                if abs(score)<.92:break
                found.append((start+best-p,score))
            if len(found)!=3 or np.ptp([v[0] for v in found])>40 or np.mean([abs(v[1]) for v in found])<.95:continue
            offset=int(np.median([v[0] for v in found])); st=max(0,-offset); en=min(n,m-offset)
            if (en-st)/n<.90:continue
            u=a[st:en].astype(np.float64);v=b[st+offset:en+offset].astype(np.float64)
            u-=u.mean();v-=v.mean(); r=float(np.dot(u,v)/max(1e-20,np.linalg.norm(u)*np.linalg.norm(v)))
            if abs(r)<.96:continue
            out.append(dict(path1=rows[i]['path'],path2=rows[j]['path'],corpus1=rows[i]['corpus'],corpus2=rows[j]['corpus'],
                seconds1=rows[i]['seconds'],seconds2=rows[j]['seconds'],lag_s=offset/4000,norm_correlation=r,overlap=(en-st)/n))
    return out,count,len(reps),sum(len(v)==3 for v in rec.values())


def write(path, data, columns=None):
    pd.DataFrame(data,columns=columns).to_csv(path,index=False,encoding='utf-8-sig')


def aggregate(data, keys):
    out=[]
    for key,g in data.groupby(keys,dropna=False,sort=False):
        if not isinstance(key,tuple):key=(key,)
        r=dict(zip(keys,key)); v=g[g.status=='ok']; s=v.seconds; dur=s.quantile([0,.05,.25,.5,.75,.95,1.]); med=[]
        dur_lo=max(0.,dur.get(.25,0.)-1.5*(dur.get(.75,0.)-dur.get(.25,0.))); dur_hi=dur.get(.75,0.)+1.5*(dur.get(.75,0.)-dur.get(.25,0.))
        r.update(n_files=len(g),n_read=len(v),seconds_total=s.sum(),p00_s=dur.iloc[0],p05_s=dur.iloc[1],p25_s=dur.iloc[2],
            median_s=dur.iloc[3],p75_s=dur.iloc[4],p95_s=dur.iloc[5],p100_s=dur.iloc[6],
            median_silence=v.silence_ratio.median(),p25_silence=v.silence_ratio.quantile(.25),p75_silence=v.silence_ratio.quantile(.75),
            median_dbfs=v.rms_dbfs.replace(-np.inf,np.nan).median(),p25_dbfs=v.rms_dbfs.replace(-np.inf,np.nan).quantile(.25),p75_dbfs=v.rms_dbfs.replace(-np.inf,np.nan).quantile(.75),
            n_any_clip=int(v.any_clip.eq(True).sum()),n_run3_clip=int(v.run3_clip.eq(True).sum()),n_digital_zero=int(v.digital_zero.eq(True).sum()),
            n_short=int(v.absolute_short.eq(True).sum()),n_long=int(v.absolute_long.eq(True).sum()),
            iqr_lo_s=dur_lo,iqr_hi_s=dur_hi,n_below_iqr=int((s<dur_lo).sum()) if len(s)>=8 else None,n_above_iqr=int((s>dur_hi).sum()) if len(s)>=8 else None)
        for c in ('extension','samplerate_hz','channels','bit_depth','subtype'):
            r[c+'_counts']='; '.join(f'{k if pd.notna(k) else "N/A"}:{v}' for k,v in g[c].value_counts(dropna=False).items())
        out.append(r)
    return out


def run(out,workers):
    import json
    out.mkdir(parents=True,exist_ok=True); private=out/'private'; private.mkdir(mode=0o700,exist_ok=True)
    if (private/'audio_files.csv').exists(): raise FileExistsError(private/'audio_files.csv')
    paths=audio_paths(ROOT); mp=class_lookup(ROOT); print(f'{len(paths)} candidate media files; {len(mp)} primary recordings mapped.',flush=True)
    rows=[]; data=[]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i,(r,a) in enumerate(ex.map(scan,((p,ROOT,mp) for p in paths)),1):
            rows.append(r);data.append(a)
            if i%100==0:print('scanned',i,flush=True)
    f=pd.DataFrame(rows); write(private/'audio_files.csv',f)
    exact={}; detail=[]
    for col in ['sha256','decoded_sha256']:
        groups=f.dropna(subset=[col]).groupby(col); picks=sorted([(x,t) for x,t in groups if len(t)>1],key=lambda item:(-len(item[1]),item[0])); exact[col]=dict(groups=len(picks),files=sum(map(lambda z:len(z[1]),picks)),redundant=sum(len(t)-1 for x,t in picks),within_primary_answers=0)
        for number,(sig,t) in enumerate(picks,1):
            r=t[t.corpus.isin(['旧20名','追加8名','新版2名'])&t.role.eq('口頭回答')]
            if len(r)>1:exact[col]['within_primary_answers']+=1
            for q in t.itertuples():detail.append(dict(basis=col,group=number,group_size=len(t),path=q.path,corpus=q.corpus,role=q.role,participant_id=q.participant_id))
    write(private/'exact_duplicates.csv',detail)
    near,n_pairs,n_reps,n_anchors=near_dups(rows,data); write(private/'near_duplicate_candidates.csv',near,['path1','path2','corpus1','corpus2','seconds1','seconds2','lag_s','norm_correlation','overlap'])
    write(out/'audio_by_corpus_role.csv',aggregate(f,['corpus','role']))
    primary=f[f.label.isin(['低','中','高'])&f.role.eq('口頭回答')]
    write(out/'audio_by_class.csv',aggregate(primary,['label']))
    write(out/'audio_by_cohort_class.csv',aggregate(primary,['corpus','label']))
    for i,t in enumerate(aggregate(f,['corpus','role'])):
        sel=f.corpus.eq(t['corpus'])&f.role.eq(t['role'])&f.status.eq('ok')
        if t['n_below_iqr'] is not None:
            f.loc[sel,'iqr_length_flag']=np.select([f.loc[sel,'seconds']<t['iqr_lo_s'],f.loc[sel,'seconds']>t['iqr_hi_s']],['short','long'],default='')
    exceptions=f[(f.status!='ok')|f.get('frame_count_mismatch',pd.Series(False,index=f.index)).eq(True)|f.absolute_short.eq(True)|f.absolute_long.eq(True)|f.digital_zero.eq(True)|f.run3_clip.eq(True)|f.iqr_length_flag.isin(['short','long'])]
    write(private/'quality_flags.csv',exceptions)
    summary=dict(n_all=len(f),extensions=f.extension.value_counts().to_dict(),status=f.status.value_counts().to_dict(),
       totals=aggregate(f.assign(all='全体'),['all'])[0],exact=exact,near_pairs=len(near),near_compared_pairs=n_pairs,
       near_representatives=n_reps,near_with_three_usable_anchors=n_anchors,other_by_scope=f.corpus.value_counts().to_dict(),
       tag_counts=dict(Counter(z for v in f.embedded_tags.dropna() for z in v.split(';') if z)),
       read_frame_mismatch=int(f.get('frame_count_mismatch',pd.Series(False,index=f.index)).eq(True).sum()),
       ffmpeg=int(f.decoder.eq('FFmpeg (local)').sum()),primary_manifest_files=len(mp),mapped_present=sum(f.path.isin(mp)))
    (out/'audio_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=DEFAULT_OUT);p.add_argument('--workers',type=int,default=6)
    a=p.parse_args();run(a.out,a.workers)
