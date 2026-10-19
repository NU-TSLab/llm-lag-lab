"""保存モデルで推定する。再学習、外部通信、自動文字起こしは行わない。"""
from pathlib import Path
import argparse,json,re
import joblib
import numpy as np
import pandas as pd
from model_utils import AUDIO,TEXT,LABELS,FORMAT_VERSION,extract_audio,predict_frame,aggregate,sha256

HERE=Path(__file__).resolve().parent

def validate_manifest(d, modes, domain, policy, allow_partial=False):
    required={'participant_id','question_id','answer_audio','normal_audio'}
    if 'text_audio' in modes: required.update(TEXT)
    if required-set(d): raise ValueError(f'CSVに必要な列がありません: {sorted(required-set(d))}')
    if d.empty: raise ValueError('入力が0件です')
    d=d.copy()
    if 'session_id' not in d: d['session_id']='session1'
    for col in ['participant_id','session_id','question_id','answer_audio','normal_audio']:
        if d[col].isna().any() or d[col].astype(str).str.strip().eq('').any():
            raise ValueError(f'{col}に空欄があります')
        d[col]=d[col].astype(str).str.strip()
    if d.duplicated(['participant_id','session_id','question_id']).any():
        raise ValueError('同一被験者・セッション内に重複設問があります')
    counts=d.groupby(['participant_id','session_id']).size()
    if not allow_partial and not counts.eq(6).all():
        raise ValueError('被験者・セッションごとに6回答が必要です。収集中の参考推定だけなら --allow-partial')
    if (counts>6).any(): raise ValueError('6回答を超えています。セッションを分けてください')
    if not d.groupby(['participant_id','session_id']).normal_audio.nunique().eq(1).all():
        raise ValueError('同一セッションでは同じ基準音声を指定してください')
    if domain=='new' and policy!='none':
        raise ValueError('新しい分野に旧設問の補正値は使用できません。探索的適用を承知して --question-policy none を指定してください')
    if domain=='perovskite':
        if policy!='training': raise ValueError('既存分野の標準推定は --question-policy training を使用してください')
        if not d.question_id.isin(['q'+str(i) for i in range(1,7)]).all(): raise ValueError('既存分野の設問IDはq1～q6です')
    if 'text_audio' in modes:
        for f in TEXT:
            d[f]=pd.to_numeric(d[f],errors='raise')
            if not np.isfinite(d[f]).all(): raise ValueError(f'{f}は有限の数値が必要です')
    return d.reset_index(drop=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    inp=ap.add_mutually_exclusive_group(required=True)
    inp.add_argument('--manifest',type=Path,help='UTF-8の入力CSV。音声の相対パスはこのCSVの場所を基準とします')
    inp.add_argument('--audio',nargs='+',type=Path,help='音声のみ版の直接入力。名前はq1.wav等、末尾にq1～q6')
    ap.add_argument('--normal',type=Path,help='直接入力時の通常会話の基準音声')
    ap.add_argument('--participant',default='new_participant')
    ap.add_argument('--mode',choices=['audio','text_audio','both'],default='audio')
    ap.add_argument('--domain',required=True,choices=['perovskite','new'],help='元の設問か、新しい分野・設問かを明示')
    ap.add_argument('--question-policy',choices=['training','none'],default='training')
    ap.add_argument('--allow-partial',action='store_true',help='6回答未満の参考推定を許可。最終ラベルは空欄')
    ap.add_argument('--model-dir',type=Path,default=HERE/'artifacts')
    ap.add_argument('--output-dir',type=Path,required=True)
    args=ap.parse_args()
    modes=['audio','text_audio'] if args.mode=='both' else [args.mode]
    if args.audio:
        if args.mode!='audio' or args.normal is None:
            raise ValueError('直接入力は --mode audio と --normal が必要です。統合版はCSVを使用してください')
        records=[]
        for p in args.audio:
            match=re.search(r'(q[1-6])$',p.stem)
            if not match: raise ValueError(f'設問IDを取得できません: {p}（例: q1.wav、person_q1.wav）')
            records.append(dict(participant_id=args.participant,question_id=match.group(1),
                                answer_audio=str(p.resolve()),normal_audio=str(args.normal.resolve())))
        d=pd.DataFrame(records);base=Path.cwd()
    else:
        base=args.manifest.resolve().parent
        d=pd.read_csv(args.manifest,encoding='utf-8-sig',dtype={'participant_id':str,'session_id':str,'question_id':str})
    d=validate_manifest(d,modes,args.domain,args.question_policy,args.allow_partial)
    for col in ['answer_audio','normal_audio']:
        d[col]=d[col].map(lambda v:str((base/Path(v)).resolve()))
        if not all(Path(p).is_file() for p in d[col]): raise FileNotFoundError(f'{col}に存在しないファイルがあります')
    if d.answer_audio.duplicated().any(): raise ValueError('同じ回答音声を複数回指定しています')
    if set(d.answer_audio)&set(d.normal_audio): raise ValueError('回答音声を基準音声として兼用できません')
    out=args.output_dir.resolve()
    if out.exists() and any(out.iterdir()): raise ValueError('出力先が空ではありません。新しいフォルダを指定してください')
    bundles={m:joblib.load(args.model_dir/f'{m}_model.joblib') for m in modes}
    for m,b in bundles.items():
        if b.get('format_version')!=FORMAT_VERSION or b.get('mode')!=m: raise ValueError('モデル形式・種類が一致しません')
    settings=bundles[modes[0]]['audio_settings']
    assert all(b['audio_settings']==settings for b in bundles.values())
    cache={};checks=[];hashes={};notes=[]
    if args.domain=='new':
        notes.append('新分野への探索的適用。旧質問中央値補正を省略しており、報告したLOPO精度は適用できません。')
    for i,r in d.iterrows():
        for col,prefix in [('answer_audio',''),('normal_audio','normal_')]:
            path=r[col]
            if path not in cache:
                hashes[path]=sha256(path);v,qc=extract_audio(path,settings);cache[path]=v
                checks.append(dict(audio_file=path,**qc))
                if qc['clipped_sample_fraction']>.001: notes.append(f'音割れの可能性: {path}')
            for f in AUDIO:d.loc[i,prefix+f]=cache[path][f]
        print(f'[音声抽出] {i+1}/{len(d)}',flush=True)
    for b in bundles.values():
        known=set(d.participant_id)&set(b['training_participants'])
        if known: notes.append('学習時と同じ被験者IDを含みます。未知被験者の独立検証ではありません: '+','.join(sorted(known)))
    if 'text_audio' in bundles:
        for f,(lo,hi) in bundles['text_audio']['text_ranges'].items():
            if ((d[f]<lo)|(d[f]>hi)).any():notes.append(f'{f}が学習時範囲[{lo:.3g},{hi:.3g}]外。尺度の互換性を確認してください')
    answers=[];participants=[]
    for mode,b in bundles.items():
        p=predict_frame(b,d,args.question_policy)
        for i,r in d.iterrows():
            answers.append(dict(mode=mode,participant_id=r.participant_id,session_id=r.session_id,question_id=r.question_id,
                answer_audio=r.answer_audio,diagnostic_label=str(LABELS[p[i].argmax()]),
                **{'prob_'+str(z):float(p[i,j]) for j,z in enumerate(LABELS)}))
        for (pid,session),g in d.groupby(['participant_id','session_id'],sort=True):
            agg=aggregate(p[g.index]);label=str(LABELS[agg.argmax()]);complete=len(g)==6
            participants.append(dict(mode=mode,participant_id=pid,session_id=session,answer_count=len(g),
                predicted_label=label if complete else '',provisional_label=label if not complete else '',
                status=('complete_exploratory_transfer' if args.domain=='new' else 'complete') if complete else 'partial_diagnostic_only',
                **{'prob_'+str(z):float(agg[j]) for j,z in enumerate(LABELS)},
                max_probability=float(agg.max()),seen_training_id=pid in b['training_participants']))
    assert all(sha256(path)==h for path,h in hashes.items()), '処理中に入力が変更されました'
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(answers).to_csv(out/'answer_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(participants).to_csv(out/'participant_predictions.csv',index=False,encoding='utf-8-sig')
    d.to_csv(out/'extracted_features.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(checks).to_csv(out/'audio_quality_checks.csv',index=False,encoding='utf-8-sig')
    notes+=['予測確率は未校正で、正解確率の保証ではありません。',
            '回答単位ラベルは被験者ラベルを教師とした診断値で、各回答の正誤を意味しません。',
            '同じ被験者を別名にしても未知被験者にはなりません。新分野・閲覧条件・収録条件の変更は別途評価が必要です。']
    meta=dict(domain=args.domain,question_policy=args.question_policy,audio_settings=settings,
        model_sha256={m:sha256(args.model_dir/f'{m}_model.joblib') for m in modes},
        input_sha256=hashes,warnings=list(dict.fromkeys(notes)),external_network_used=False,
        retrained=False,model_evaluation={m:b['evaluation'] for m,b in bundles.items()})
    (out/'prediction_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'注意事項.md').write_text('# 推定時の注意\n\n'+'\n'.join('- '+n for n in dict.fromkeys(notes))+'\n',encoding='utf-8')
    print(pd.DataFrame(participants).to_string(index=False));print('保存先:',out)

if __name__=='__main__':main()
