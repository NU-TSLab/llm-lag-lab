"""回答音声をローカルWhisperで日本語文字起こし。原音を変更せず再開可能。"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import time

HERE=Path(__file__).resolve().parent
DEFAULT_INPUT=HERE/'input_audio/participant001/session1/answers'
DEFAULT_OUTPUT=HERE/'transcriptions/session1'

def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def atomic_text(path,text,encoding='utf-8'):
    temp=path.with_name(path.name+'.tmp')
    with temp.open('w',encoding=encoding,newline='') as f:
        f.write(text)
    os.replace(temp,path)

def resume_state(target,txt,source_hash,config):
    if not target.exists() and not txt.exists():return 'pending'
    if not target.exists() or not txt.exists():return 'conflict'
    try: stored=json.loads(target.read_text(encoding='utf-8'))
    except (OSError,ValueError):return 'conflict'
    return 'done' if stored.get('audio_sha256')==source_hash and stored.get('configuration')==config else 'conflict'

def export_csv(output,files):
    rows=[]
    for p in files:
        j=output/'json'/f'{p.stem}.json';t=output/'text'/f'{p.stem}.txt'
        if not j.exists() or not t.exists():continue
        try:r=json.loads(j.read_text(encoding='utf-8'))
        except (ValueError,OSError):continue
        # 人間がTXTを修正した場合は編集を維持し、一覧も現TXTから作る。
        text=t.read_text(encoding='utf-8').strip()
        rid=p.stem;pid,q=rid.rsplit('_q',1) if '_q' in rid else (rid,'')
        rows.append(dict(audio_file=p.name,participant_id=pid,question_id='q'+q if q else '',
            transcript=text,transcript_file=str(t),segment_json=str(j),
            audio_sha256=r['audio_sha256'],model=r['configuration']['checkpoint'],
            duration_seconds=r['duration_seconds'],processing_seconds=r['processing_seconds'],
            text_edited_after_asr=text!=r['text'].strip(),human_review_required=True))
    temp=output/'transcriptions.csv.tmp'
    fields=['audio_file','participant_id','question_id','transcript','transcript_file','segment_json',
            'audio_sha256','model','duration_seconds','processing_seconds','text_edited_after_asr','human_review_required']
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(temp,output/'transcriptions.csv')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir',type=Path,default=DEFAULT_INPUT)
    ap.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    ap.add_argument('--model',default='large-v3',help='保存済みWhisperモデル名、またはローカル.ptパス')
    ap.add_argument('--model-dir',type=Path,default=Path.home()/'.cache/whisper')
    ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    ap.add_argument('--threads',type=int,default=8)
    ap.add_argument('--limit',type=int,help='先頭N件だけ試す')
    ap.add_argument('--check',action='store_true',help='入力・依存・モデルを確認するだけ。文字起こししない')
    args=ap.parse_args()
    if args.threads<1 or (args.limit is not None and args.limit<1):ap.error('threads/limitは1以上です')
    src=args.input_dir.resolve();out=args.output_dir.resolve()
    if not src.is_dir():ap.error(f'入力フォルダがありません: {src}')
    if out==src or out in src.parents:ap.error('出力先を入力フォルダまたはその親にできません')
    files=sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower()=='.wav')
    if not files:ap.error('対象WAVがありません')
    if len({p.stem for p in files})!=len(files):ap.error('拡張子を除くファイル名が重複しています')
    all_files=files
    if args.limit:files=files[:args.limit]
    import numpy as np
    import soundfile as sf
    import librosa
    import torch
    import whisper
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available():ap.error('CUDAを利用できません。cpuまたはautoを指定してください')
    checkpoint=Path(args.model).expanduser() if args.model.endswith('.pt') else args.model_dir/f'{args.model}.pt'
    checkpoint=checkpoint.resolve()
    if not checkpoint.is_file():ap.error(f'ローカルモデルがありません: {checkpoint}。自動ダウンロードは行いません')
    config=dict(checkpoint=str(checkpoint),checkpoint_bytes=checkpoint.stat().st_size,
        checkpoint_mtime_ns=checkpoint.stat().st_mtime_ns,language='ja',task='transcribe',
        temperature=0,condition_on_previous_text=False,word_timestamps=True,
        fp16=device=='cuda',whisper_version=getattr(whisper,'__version__','unknown'))
    pending=[];conflicts=[];hashes={};duration=0.
    for p in files:
        info=sf.info(p);duration+=info.duration
        hashes[p.name]=sha256(p)
        state=resume_state(out/'json'/f'{p.stem}.json',out/'text'/f'{p.stem}.txt',hashes[p.name],config)
        if state=='pending':pending.append(p)
        elif state=='conflict':conflicts.append(p.name)
    print(f'音声: {len(all_files)}件 / 今回の対象: {len(files)}件 / 未処理: {len(pending)}件 / 競合: {len(conflicts)}件',flush=True)
    print(f'対象録音の合計: {duration/60:.1f}分 / モデル: {checkpoint.name} / 実行: {device}',flush=True)
    print(f'保存先: {out}\n音声送信・モデル自動ダウンロードは行いません。',flush=True)
    if conflicts:ap.error('入力・設定が違う、または出力が不完全です。別の出力フォルダを指定してください: '+', '.join(conflicts))
    if args.check:return
    (out/'text').mkdir(parents=True,exist_ok=True);(out/'json').mkdir(exist_ok=True)
    if not pending:
        export_csv(out,all_files);print('すべて処理済みです。TXTの編集は保持しました。',flush=True);return
    torch.set_num_threads(args.threads)
    print('モデル読込中…',flush=True)
    # 名前ではなく実在.ptパスを渡すことでWhisperのネットワーク取得を回避。
    model=whisper.load_model(str(checkpoint),device=device)
    completed=0;failures=[];started=time.monotonic()
    try:
        for i,p in enumerate(pending,1):
            print(f'[{i}/{len(pending)}] 開始: {p.name}',flush=True)
            one=time.monotonic()
            try:
                audio,rate=sf.read(p,dtype='float32',always_2d=True)
                audio=audio.mean(axis=1)
                if not len(audio) or not np.isfinite(audio).all():raise ValueError('空音声または非有限値')
                if np.max(np.abs(audio))<1e-7:raise ValueError('無音音声です。推測の文字列を生成せず停止します')
                seconds=len(audio)/rate
                if rate!=16000:audio=librosa.resample(audio,orig_sr=rate,target_sr=16000)
                result=model.transcribe(np.asarray(audio,dtype=np.float32),language='ja',task='transcribe',
                    fp16=device=='cuda',temperature=0,condition_on_previous_text=False,
                    word_timestamps=True,verbose=False)
                if sha256(p)!=hashes[p.name]:raise ValueError('処理中に原音が変更されました')
                elapsed=time.monotonic()-one
                result.update(audio_file=str(p),audio_sha256=hashes[p.name],configuration=config,
                    duration_seconds=seconds,processing_seconds=elapsed,human_review_required=True,
                    notes='未校正のASR結果。フィラー・誤読の忠実な再現や単語時刻の正確さは保証しない。')
                text=result['text'].strip()+'\n'
                atomic_text(out/'json'/f'{p.stem}.json',json.dumps(result,ensure_ascii=False,indent=2))
                atomic_text(out/'text'/f'{p.stem}.txt',text)
                completed+=1
                export_csv(out,all_files)
                print(f'[{i}/{len(pending)}] 保存完了: {p.name} / {elapsed:.1f}秒 / 経過{(time.monotonic()-started)/60:.1f}分',flush=True)
            except Exception as exc:
                failures.append(dict(audio_file=p.name,error=f'{type(exc).__name__}: {exc}'))
                print(f'失敗: {p.name}: {exc}',flush=True)
                if torch.cuda.is_available():torch.cuda.empty_cache()
    except KeyboardInterrupt:
        print('\n中断しました。完了ファイルは保存済みです。同じコマンドで未処理分から再開できます。',flush=True)
        raise SystemExit(130)
    finally:
        export_csv(out,all_files)
        atomic_text(out/'last_run.json',json.dumps(dict(input_dir=str(src),output_dir=str(out),
            configuration=config,selected_count=len(files),newly_completed=completed,failures=failures,
            elapsed_seconds=time.monotonic()-started,input_sha256=hashes,external_network_used=False),ensure_ascii=False,indent=2))
    print(f'完了: 新規成功{completed}件 / 失敗{len(failures)}件 / {out}',flush=True)
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
