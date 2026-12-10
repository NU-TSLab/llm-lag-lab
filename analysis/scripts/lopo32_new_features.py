"""Prepare 4 participants' features in a new output directory; never edit sources."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import functools
from hashlib import file_digest
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT/'audio_inputs/新規'
OUT = ROOT/'analysis/20261210_lopo32'
PEOPLE = {'P029': ('翔','kakeru'), 'P030': ('松本','matumoto'),
          'P031': ('小嶋','ozima'), 'P032': ('押尾','osio')}
MODEL = Path('/home/ts-lab/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3/snapshots/edaa852ec7e145841d8ffdb056a99866b5f0a478')
CORE = ['onset','run_mean','ratio']
TEXT = ['sentence_score','vocabulary_score']


def sha(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def source_rows():
    rows = []
    for pid, (_,stem) in PEOPLE.items():
        for q in [f'q{i}' for i in range(1,7)]+['normal']:
            prefix = 'kekaru' if (pid,q)==('P029','q2') else stem
            p = INPUT/('normal' if q=='normal' else 'answer')/f'{prefix}_{q}.wav'
            rows.append(dict(participant_id=pid,question_id=q,path=p,sha256=sha(p)))
    assert len({r['sha256'] for r in rows}) == 28
    assert {r['path'] for r in rows} == set(INPUT.glob('*/*.wav'))
    return rows


def load(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def transcribe(out, model, workers):
    from faster_whisper import WhisperModel
    private = out/'private/asr'
    private.mkdir(parents=True,exist_ok=True,mode=0o700)
    fw = WhisperModel(str(model),device='cpu',compute_type='int8',cpu_threads=3,num_workers=workers,local_files_only=True)

    def one(r):
        p = r['path']; pid,q=r['participant_id'],r['question_id']; dest=private/f'{pid}_{q}.json'
        if dest.exists():
            assert json.loads(dest.read_text())['sha256']==r['sha256']
            return
        seg, info = fw.transcribe(str(p),language='ja',task='transcribe',beam_size=1,
            word_timestamps=True,vad_filter=False,condition_on_previous_text=False,temperature=0.)
        a=[dict(start=x.start,end=x.end,text=x.text,
                words=[dict(word=w.word,start=w.start,end=w.end,probability=w.probability) for w in (x.words or [])]) for x in seg]
        assert sha(p)==r['sha256']
        with dest.open('x',encoding='utf-8') as f:
            json.dump(dict(participant_id=pid,question_id=q,sha256=r['sha256'],duration=info.duration,segments=a),f,ensure_ascii=False)
        print(pid,q,'ASR:',sum(len(x['text']) for x in a),'characters',flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one,[r for r in source_rows() if r['question_id']!='normal']))


def acoustics(out):
    import librosa
    import numpy as np
    import pandas as pd
    d=load('lopo32_frozen_vad',ROOT/'20261029/six_step_diagnostics/analyze.py')
    src=source_rows()
    old=pd.read_csv(ROOT/'20261028/extended_vad_search/source_hashes_private.csv')
    assert not (set(old.sha256) & {r['sha256'] for r in src})
    frames=[]
    for r in src:
        a, sr = librosa.load(r['path'],sr=16000,mono=True)
        assert sr==16000 and len(a)>512 and np.isfinite(a).all()
        frames.append(20*np.log10(librosa.feature.rms(y=a,frame_length=512,hop_length=160,center=True)[0]+1e-10))
    d.r.G.update(db=frames,qlo=np.array([np.percentile(x,10) for x in frames]),
                 qhi=np.array([np.percentile(x,90) for x in frames]),peaks=np.array([x.max() for x in frames]))
    v,qc=d.r.features(d.WIN)
    if v is None:
        raise ValueError(f'Frozen detector found no activity: {qc}')
    (out/'private').mkdir(exist_ok=True,mode=0o700)
    with (out/'private/source_manifest.csv').open('x',encoding='utf-8-sig') as f:
        pd.DataFrame(src).to_csv(f,index=False)
    with (out/'new_acoustic_features.csv').open('x',encoding='utf-8-sig') as f:
        pd.DataFrame([dict(participant_id=r['participant_id'],question_id=r['question_id'],**dict(zip(CORE,x)))
                      for r,x in zip(src,v)]).to_csv(f,index=False)
    print('Audio features:',len(v),'recordings; no SHA-256 overlap with old 196.',flush=True)


def text_features(out):
    import numpy as np
    import pandas as pd
    import spacy
    import torch
    vocab_dir=ROOT/'20261022/vocabulary_stability_repair'
    sys.path[:0]=[str(ROOT),str(vocab_dir)]
    from audit_db import connect, rows as query
    from embedding_utils import PlamoEmbedder
    from scorer import StableScorer
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261022)
    legacy=load('lopo32_sentence_reference',ROOT/'20260803/理解度推定.py')
    history=pd.read_csv(vocab_dir/'recomputed_text_features_168.csv')
    conn=connect()
    try:
        assert query(conn,'SHOW transaction_read_only')[0]['transaction_read_only']=='on'
        sources=query(conn, 'SELECT source, count(*) AS n, count(participant_id) AS with_participant '
            'FROM sentence_difficulty WHERE vector IS NOT NULL GROUP BY source ORDER BY source')
        assert sum(v['n'] for v in sources)>0 and all(v['with_participant']==0 and 'independent bank' in v['source'] for v in sources)
        nlp=spacy.load('ja_ginza')
        emb=PlamoEmbedder();emb.model.eval();emb.encode=functools.lru_cache(maxsize=1000)(emb.encode)
        scorer=StableScorer(nlp,emb.encode)
        repo=legacy.PerovskiteRepository.__new__(legacy.PerovskiteRepository)
        repo.connection=conn;repo.embedder=emb
        checks=[]
        for i in [0,7,120,147]:
            h=history.iloc[i];s=repo.sentence_score(h.transcription,h.participant_id); v=scorer.v1(h.transcription)[0]
            checks.append(dict(row=i,sentence_diff=float(s-h.sentence_score),vocab_diff=float(v-h.vocabulary_v1)))
        assert max(abs(x['sentence_diff']) for x in checks)<.0005 and max(abs(x['vocab_diff']) for x in checks)<.015, checks
        print('Historical text checks passed',checks,flush=True)
        xs=[]
        for r in source_rows():
            pid,q=r['participant_id'],r['question_id']
            if q=='normal':continue
            entry=json.loads((out/'private/asr'/f'{pid}_{q}.json').read_text())
            assert entry['sha256']==r['sha256'] and entry['participant_id']==pid and entry['question_id']==q
            content=''.join(seg['text'] for seg in entry['segments']).strip()
            scores=[repo.sentence_score(content,pid),scorer.v1(content)[0]] if content else [np.nan,np.nan]
            xs.append(dict(participant_id=pid,question_id=q,**dict(zip(TEXT,scores)),asr_chars=len(content)))
            print(pid,q,'text features (ASR chars):',len(content),flush=True)
        with (out/'new_text_features.csv').open('x',encoding='utf-8-sig') as f:
            pd.DataFrame(xs).to_csv(f,index=False)
        with (out/'text_feature_checks.json').open('x',encoding='utf-8') as f:
            json.dump(dict(sentence_reference=sources,reproduction_checks=checks,n_new_answers=len(xs)),f,ensure_ascii=False,indent=2)
    finally:
        conn.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['asr','audio','text']);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--model',type=Path,default=MODEL);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
        NUMBA_CACHE_DIR=str(a.out.resolve()/'cache/numba'))
    if a.step=='asr':transcribe(a.out,a.model,a.workers)
    elif a.step=='audio':acoustics(a.out)
    else:text_features(a.out)
