"""Label-free, reproducible three-VAD listening audit. Never edits inputs."""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='1'
import sys,json,hashlib,time,itertools,html,warnings,importlib.metadata
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT/'vendor_packages'))
import numpy as np
import pandas as pd
import librosa,soundfile as sf,torch
from silero_vad import load_silero_vad,get_speech_timestamps
from rVADfast import rVADfast
SEED=20261107; SR=16000; HOP=.01
METHODS=['energy','silero','rvad']
CFG=dict(alpha=.425,cap_db=25.,shift_db=1.,min_speech_seconds=.08,gap_seconds=.20)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def save(df,p): pd.DataFrame(df).to_csv(p,index=False,encoding='utf-8-sig')
def dump(x,p):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def spans(mask):return np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2)
def energy_masks(y):
    db=20*np.log10(librosa.feature.rms(y=y,frame_length=512,hop_length=160,center=True)[0]+1e-10)
    th=max(np.percentile(db,10)+CFG['alpha']*(np.percentile(db,90)-np.percentile(db,10)),db.max()-CFG['cap_db'])+CFG['shift_db']
    raw=db>th
    for s,e in spans(raw):
        if e-s<8:raw[s:e]=False
    joined=raw.copy()
    for s,e in spans(~joined):
        if s>0 and e<len(joined) and e-s<20:joined[s:e]=True
    return raw,joined,float(th)
def mask_intervals(mask):return [[round(s*.01,4),round(e*.01,4)] for s,e in spans(mask)]
def feature(mask,t):
    r=spans(mask)
    if not len(r):return dict(onset=np.nan,run_mean=np.nan,speech_ratio=np.nan)
    s,e=r[0,0],r[-1,1]
    return dict(onset=float(s*.01),run_mean=float(np.mean((r[:,1]-r[:,0])*.01)),speech_ratio=float(mask[s:e].mean()))
def get_sources():
    old=ROOT/'20261028/extended_vad_search'
    src=pd.read_csv(old/'source_hashes_private.csv')
    mapping=pd.read_csv(old/'recording_map.csv');snapshot=pd.read_csv(old/'input_snapshot.csv',usecols=['participant_id','question_id','cohort'])
    meta={}
    for m,d in zip(mapping.itertuples(),snapshot.itertuples()):
        meta[m.answer]=dict(participant_id=d.participant_id,question=d.question_id,cohort=d.cohort,kind='answer')
        meta[m.baseline]=dict(participant_id=d.participant_id,question='baseline',cohort=d.cohort,kind='baseline')
    for k,v in meta.items():
        for a,b in v.items():src.loc[src.recording==k,a]=b
    assert len(src)==196 and src.kind.notna().all()
    return src

def extract(src):
    cache=OUT/'private';cache.mkdir(exist_ok=True);cache.chmod(0o700)
    model=load_silero_vad(); rv=rVADfast(); features=[];quality=[];pairs=[];start=time.monotonic()
    for r in src.itertuples():
        path=Path(r.path);assert sha(path)==r.sha256, f'Source changed: {path}'
        dest=cache/f'recording_{r.recording:03d}.npz'
        if dest.exists():
            z=np.load(dest);assert str(z['sha'])==r.sha256
            masks=np.stack([z[m] for m in METHODS]);t=z['times'];q=json.loads(str(z['quality']))
        else:
            y,_=librosa.load(path,sr=SR,mono=True)
            duration=len(y)/SR; n=int(np.ceil(duration/.01));t=(np.arange(n)+.5)*.01
            raw,em,th=energy_masks(y)
            energy=em[np.minimum(np.arange(n),len(em)-1)]
            # Native 512-sample model chunks and reset inside official get_speech_timestamps.
            seg=get_speech_timestamps(torch.from_numpy(y.copy()),model,threshold=.5,sampling_rate=SR,
                min_speech_duration_ms=80,min_silence_duration_ms=200,speech_pad_ms=0,return_seconds=False)
            sm=np.zeros(n,bool)
            for s in seg:sm|=(t>=s['start']/SR)&(t<s['end']/SR)
            with warnings.catch_warnings(record=True) as ws:
                labels,times=rv(y.copy(),SR)
            assert len(labels)>0 and np.isfinite(labels).all()
            rm=np.interp(t,np.asarray(times)+.0125,np.asarray(labels),left=0,right=0)>=.5
            masks=np.stack([energy,sm,rm])
            q=dict(recording=int(r.recording),duration=duration,energy_threshold_db=th,
                clipped_fraction=float(np.mean(abs(y)>=.999)),rms=float(np.sqrt(np.mean(y*y))),
                peak=float(abs(y).max()),rvad_warnings='; '.join(str(w.message) for w in ws),
                silero_native_chunk_ms=32,rvad_frame_ms=25,rvad_hop_ms=10)
            np.savez_compressed(dest,**dict(zip(METHODS,masks)),energy_unmerged=raw[:n],times=t,sha=r.sha256,quality=json.dumps(q))
            dest.chmod(0o600)
        quality.append(q)
        for i,m in enumerate(METHODS):
            features.append(dict(recording=r.recording,participant_id=r.participant_id,question=r.question,
                kind=r.kind,cohort=r.cohort,method=m,active_seconds=float(masks[i].sum()*.01),**feature(masks[i],t)))
        for i,j in itertools.combinations(range(3),2):
            pairs.append(dict(recording=r.recording,method1=METHODS[i],method2=METHODS[j],
                disagreement_fraction=float(np.mean(masks[i]!=masks[j])),
                intersection_over_union=float(np.sum(masks[i]&masks[j])/max(1,np.sum(masks[i]|masks[j])))))
        if r.recording%10==0:print(f'[{r.recording+1}/{len(src)}] {time.monotonic()-start:.1f}s',flush=True)
    save(features,OUT/'features_by_detector.csv');save(quality,OUT/'recording_quality.csv');save(pairs,OUT/'detector_disagreements.csv')

def select(src):
    rng=np.random.default_rng(SEED);rows=[]
    for r in src.itertuples():
        z=np.load(OUT/'private'/f'recording_{r.recording:03d}.npz');m=np.stack([z[k] for k in METHODS])
        # Disjoint 2s target cells; incomplete final cell excluded from sampling frame.
        for cell in range(int(r.duration//2)):
            s=cell*2.;e=s+2.;idx=(z['times']>=s)&(z['times']<e);v=m[:,idx]
            rows.append(dict(recording=int(r.recording),participant_id=r.participant_id,
                kind=r.kind,cohort=r.cohort,stratum=f'{r.kind}_{r.cohort}',start=s,end=e,
                disagreement=float(np.mean((v.sum(axis=0)>0)&(v.sum(axis=0)<3))),
                onset_priority=bool(s<6)))
    pool=pd.DataFrame(rows); selected=[];used=set();population={}
    # Equal 6 cells from each of 4 strata, random without replacement within strata.
    for group,g in pool.groupby('stratum',sort=True):
        population[group]=len(g)
        for ix in rng.choice(g.index,size=6,replace=False):
            row=pool.loc[ix].to_dict();row.update(selection='random',population_cells=len(g),sample_cells=6)
            selected.append(row);used.add((row['recording'],row['start']))
    counts={}; rec_counts={}
    def take(candidates,n):
        done=0
        for _,row in candidates.sort_values(['disagreement','recording','start'],ascending=[False,True,True]).iterrows():
            d=row.to_dict();key=(d['recording'],d['start']);pid=d['participant_id'];rec=d['recording']
            if key in used or counts.get(pid,0)>=2 or rec_counts.get(rec,0)>=1 or d['disagreement']<=0:continue
            used.add(key);counts[pid]=counts.get(pid,0)+1;rec_counts[rec]=rec_counts.get(rec,0)+1
            d.update(selection='disagreement',population_cells=None,sample_cells=None)
            selected.append(d);done+=1
            if done==n:break
        return done
    # Reserve 3 detector-zero recordings; no comprehension labels or model predictions used.
    f=pd.read_csv(OUT/'features_by_detector.csv')
    zeros=sorted(f.loc[f.onset.isna(),'recording'].unique())
    assert len(zeros)==3, 'Revisit predeclared 48-item allocation if detector zero count changes'
    for rec in zeros:assert take(pool[pool.recording==rec],1)==1
    for cohort in ['old20','new8']:
        assert take(pool[(pool.kind=='answer')&pool.onset_priority&(pool.cohort==cohort)],4)==4
        n=3 if cohort=='old20' else 6
        assert take(pool[(pool.kind=='answer')&~pool.onset_priority&(pool.cohort==cohort)],n)==n
        assert take(pool[(pool.kind=='baseline')&(pool.cohort==cohort)],2)==2
    order=rng.permutation(len(selected));selected=[selected[i] for i in order]
    assert len({(x['recording'],x['start']) for x in selected})==48
    reviewer=OUT/'reviewer';reviewer.mkdir(exist_ok=True);clips=reviewer/'clips';clips.mkdir(exist_ok=True)
    public=[];private=[]
    for i,row in enumerate(selected,1):
        r=src.set_index('recording').loc[row['recording']];rid=f'A{i:03d}'
        y,_=librosa.load(r.path,sr=SR,mono=True)
        # Identical clip content regardless of selection group; no predicted event labels.
        cstart=max(0,row['start']-2);cend=min(len(y)/SR,row['end']+2)
        cp=clips/f'{rid}.wav';sf.write(cp,y[round(cstart*SR):round(cend*SR)],SR,subtype='PCM_16')
        pub=dict(audit_id=rid,filename=Path(r.path).name,source_path=r.path,
            clip_start_original_s=cstart,clip_end_original_s=cend,
            focus_start_original_s=row['start'],focus_end_original_s=row['end'],
            focus_start_clip_s=row['start']-cstart,focus_end_clip_s=row['end']-cstart,
            clip_file=f'clips/{rid}.wav',events='',speech_intervals_clip_seconds='',uncertain='',notes='')
        public.append(pub);private.append(dict(audit_id=rid,**row))
    save(public,reviewer/'確認票.csv');save(private,OUT/'private'/'selection_key.csv')
    dump(public,reviewer/'items.json')
    dump(dict(seed=SEED,total_recordings=196,answer_recordings=168,baseline_recordings=28,
        selection_counts=dict(random=24,disagreement=24),random_strata_cells=population,
        target_seconds=2,context_seconds_each_side=2,
        random_sampling='6 disjoint complete 2-second cells uniformly without replacement per answer/baseline x old/new stratum. Trailing <2s excluded; use stratum weights for pooled estimates.',
        targeted_sampling='3 detector-zero recordings;8 answer cells within first6s (4old+4new);9 later (3old+6new);4 baseline (2old+2new). Descending three-way disagreement, max2 targeted cells/person and1/recording. 12old+12new targeted total.',
        blindness='Reviewer files omit comprehension scores/classes, explicit cohort labels, detector identities/predictions, disagreement values, selection group. Original filenames and paths remain visible as requested, so cohort and prior judgments may be inferable; not complete anonymization.',
        human_ground_truth=False,external_audio_upload=False,denoising=False,
        raw_audio_modified=False,energy_config=CFG,
        silero=dict(version='6.2.3',threshold=.5,min_speech_ms=80,min_silence_ms=200,pad_ms=0,native_chunk_samples=512),
        rvad=dict(distribution_version=importlib.metadata.version('rVADfast'),defaults=vars(rVADfast()),alignment='Frame start timestamp +12.5ms, nearest interpolation at10ms centers; edges non-speech. Approximate cross-method grid.'),
            packages={k:importlib.metadata.version(k) for k in ['torch','librosa','numpy','scipy','soundfile']},
        script_sha256=sha(Path(__file__)),
        model_sha256=sha(OUT/'vendor_packages/silero_vad/data/silero_vad.jit')),
        OUT/'protocol.json')
    return public

def render(items):
    cards=[]
    for r in items:
        h=html.escape
        cards.append(f'''<section data-id="{r['audit_id']}"><h2>{r['audit_id']}　{h(r['filename'])}</h2>
<p>原音 <a href="{h(r['source_path'])}">{r['focus_start_original_s']:.2f}〜{r['focus_end_original_s']:.2f}秒</a> を確認。<br>
切り抜き音声内の <b>{r['focus_start_clip_s']:.2f}〜{r['focus_end_clip_s']:.2f}秒</b> が確認対象（その前後は文脈です）。</p>
<audio controls preload="none" src="{r['clip_file']}"></audio><button onclick="focusPlay(this,{r['focus_start_clip_s']},{r['focus_end_clip_s']})">対象2秒を再生</button>
<p>対象内にある音（複数可）：{''.join(f'<label><input type="checkbox" value="{v}" class="event">{v}</label> ' for v in ['説明・回答の発話','フィラー・ためらい声','呼吸','物音・背景音','無音'])}</p>
<p>対象内の発話区間（切り抜き音声内の秒数）：<input class="intervals" placeholder="例 2.10-2.80;3.05-4.00 ／ 発話なしは none"></p>
<p><button onclick="setIntervalText(this,'{r['focus_start_clip_s']:.2f}-{r['focus_end_clip_s']:.2f}')">対象すべて発話</button><button onclick="setIntervalText(this,'none')">発話なし</button><button onclick="setIntervalText(this,'')">未確認に戻す</button></p>
<p><label><input type="checkbox" class="uncertain">区別困難・時刻に自信なし</label></p>
<textarea class="notes" placeholder="任意の補足。『うーん』等の内容、聞き取りにくい理由など"></textarea></section>''')
    page='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>音声区間の確認票</title>
<style>body{font-family:sans-serif;max-width:1000px;margin:30px auto;padding:15px;line-height:1.7}section{border:1px solid #aaa;padding:20px;margin:20px 0}input.intervals{width:65%}textarea{width:95%;height:50px}button{margin:8px;padding:8px}header{background:#eef5fa;padding:20px}audio{max-width:100%}</style>
<header><h1>発話・フィラー・呼吸・物音の確認</h1><p>48区間です。各音声の太字の2秒だけを判定し、前後は文脈として聴いてください。理解度の採点ではありません。</p>
<p>「発話区間」には説明、フィラー（えーと等）、有声のためらい・うなり声を含めます。息だけの音、物音、無音は含めません。無声子音も発話です。声か息か判断できなければ「区別困難」にチェックしてください。意味のある回答開始の判定とは別です。</p>
<p>例：対象が切り抜き内2〜4秒で、2.1〜2.8秒と3.05〜4秒に話していれば <code>2.10-2.80;3.05-4.00</code> と記入。全体に発話なしなら <code>none</code>。未確認は空欄のままにしてください。対象外の時刻を入れないでください。</p>
<p>時刻はまず0.1秒程度の目安で構いません。その結果は粗い参照時刻として扱い、厳密な境界精度の証明には使いません。</p>
<button onclick="download()">回答をJSONとして保存</button><button onclick="exportCSV()">回答をCSVとして保存</button><input type="file" accept=".json" onchange="importSaved(this)"><span id="status"></span>
<p>入力は可能ならこのブラウザ内にも自動保存されますが、終了時は必ず保存ボタンでファイルをダウンロードしてください。外部送信はありません。保存先はブラウザ設定によります。</p></header>
'''+''.join(cards)+r'''<button onclick="download()">回答をJSONとして保存</button>
<script>
const base=ITEMS;
function values(){return base.map(r=>{let s=document.querySelector('[data-id="'+r.audit_id+'"]');return {...r,events:[...s.querySelectorAll('.event:checked')].map(x=>x.value).join(';'),speech_intervals_clip_seconds:s.querySelector('.intervals').value,uncertain:s.querySelector('.uncertain').checked,notes:s.querySelector('.notes').value}})}
function fill(data){for(let r of data){let s=document.querySelector('[data-id="'+r.audit_id+'"]');if(!s)continue;s.querySelector('.intervals').value=r.speech_intervals_clip_seconds||'';s.querySelector('.notes').value=r.notes||'';s.querySelector('.uncertain').checked=r.uncertain===true||r.uncertain==='true';s.querySelectorAll('.event').forEach(x=>x.checked=(r.events||'').split(';').includes(x.value))}}
function blobSave(data,type,name){let a=document.createElement('a');let u=URL.createObjectURL(new Blob([data],{type}));a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)}
function download(){blobSave(JSON.stringify(values(),null,2),'application/json','聴取確認_回答.json')}
function exportCSV(){let rows=values(),keys=Object.keys(rows[0]),q=x=>'"'+String(x??'').replaceAll('"','""')+'"';blobSave('\ufeff'+[keys.map(q).join(','),...rows.map(r=>keys.map(k=>q(r[k])).join(','))].join('\r\n'),'text/csv','聴取確認_回答.csv')}
function importSaved(el){let f=el.files[0];if(!f)return;f.text().then(t=>{fill(JSON.parse(t));persist()})}
function persist(){try{localStorage.setItem('vad_audit_20261107',JSON.stringify(values()));document.getElementById('status').textContent='入力内容をブラウザに保存しました'}catch(e){document.getElementById('status').textContent='自動保存不可。JSON保存ボタンを使用してください'}}
function setIntervalText(btn,value){btn.closest('section').querySelector('.intervals').value=value;persist()}
function focusPlay(btn,s,e){document.querySelectorAll('audio').forEach(a=>a.pause());let a=btn.parentElement.querySelector('audio');a.currentTime=s;a.ontimeupdate=()=>{if(a.currentTime>=e){a.pause();a.ontimeupdate=null}};a.play()}
document.addEventListener('input',persist);try{let old=localStorage.getItem('vad_audit_20261107');if(old)fill(JSON.parse(old))}catch(e){}
</script></html>'''
    page=page.replace('const base=ITEMS;', 'const base='+json.dumps(items,ensure_ascii=False).replace('</','<\\/')+';')
    (OUT/'reviewer'/'確認票.html').write_text(page,encoding='utf-8')
    lines=['# 聴取確認票','', 'HTML版は同じフォルダの `確認票.html` をブラウザで開いてください。CSVでの記入も可能です。',
           '','確認対象は各2秒、前後の音声は文脈です。発話にはフィラー・有声のためらいも含め、呼吸・物音は含めません。',
           '区別困難ならその旨を記録してください。無音の削除や理解度の採点はしません。',
           '','| ID | ファイル | 原音の確認対象（秒） | 切り抜き内の確認対象（秒） | 音声 |', '|---|---|---|---|---|']
    for r in items:lines.append(f"| {r['audit_id']} | {r['filename']} | {r['focus_start_original_s']:.2f}–{r['focus_end_original_s']:.2f} | {r['focus_start_clip_s']:.2f}–{r['focus_end_clip_s']:.2f} | [再生]({r['clip_file']}) |")
    (OUT/'reviewer'/'確認票.md').write_text('\n'.join(lines),encoding='utf-8')

def main():
    src=get_sources(); extract(src);items=select(src);render(items)
    # Verify all originals again after generation and every generated clip length.
    for r in src.itertuples():assert sha(Path(r.path))==r.sha256
    for r in items:
        info=sf.info(OUT/'reviewer'/r['clip_file']);assert abs(info.duration-(r['clip_end_original_s']-r['clip_start_original_s']))<1/SR+.00001
    dump(dict(complete=True,source_hashes_verified=len(src),clips_verified=len(items),
        reviewer_contains_scores_or_predictions=False,human_annotations_completed=False,
        validation_scope='No model performance or detector accuracy claimed before human audit.'),OUT/'validation.json')
    print('COMPLETE 196 recordings; 48 blinded listening items',flush=True)

if __name__=='__main__': main()
