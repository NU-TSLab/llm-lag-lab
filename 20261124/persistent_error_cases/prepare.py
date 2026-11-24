"""Identify unchanged weighted-label LOPO errors and copy only their existing source records."""
from pathlib import Path
import hashlib,json,shutil,sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
H=ROOT/'20261123/audio_subset_holdout';D=ROOT/'20261123/audio_middle_diagnostics';Q=ROOT/'20261124/answer_subset_evaluation'
W=ROOT/'20261113/weighted_score_audio_correlations';RMAP=ROOT/'20261028/extended_vad_search/recording_map.csv'
CAPTIONS={'train27_test1':'27名学習／1名評価（LOPO）','train25_test3':'25名学習／3名評価（既存1,000分割）','train22_test6':'22名学習／6名評価（既存1,000分割）'}

def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def csv(name,d):
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:pd.DataFrame(d).to_csv(f,index=False)

def copy(src,dst,expected=None):
    src=Path(src).resolve();src.relative_to(ROOT);dst=OUT/dst
    before=digest(src);assert expected is None or before==expected
    dst.parent.mkdir(parents=True,exist_ok=True)
    with src.open('rb') as f,dst.open('xb') as g:shutil.copyfileobj(f,g)
    after=digest(dst);assert before==after==digest(src)
    return dict(file=dst.relative_to(OUT).as_posix(),bytes=dst.stat().st_size,sha256=after)

def read():
    a=pd.read_csv(H/'participant_results.csv').query('scheme=="weighted_all28"').rename(columns={'participant_id':'id','evaluations':'n','accuracy':'acc'}).copy()
    a['correct']=np.rint(a.n*a.acc).astype(int);a['検証']='特徴量の全組合せ';a['条件']=a.model
    b=pd.read_csv(D/'primary_tables/person_all.csv').query('scheme=="weighted_all28"').rename(columns={'participant_id':'id'}).copy()
    b['検証']='基準音声補正と回答集約';b['条件']=b.config+' / '+b.aggregation
    c=pd.read_csv(Q/'個人別の全組合せ.csv').rename(columns={'accuracy':'acc'})
    c['検証']='4〜6回答の全組合せ';c['条件']=c.model+' / '+c['mode']+' / 除外 '+c.removed
    t=pd.concat([a,b,c],ignore_index=True)[['id','scope','検証','条件','n','correct','acc']]
    assert (t.n>0).all() and np.allclose(t.acc,t.correct/t.n)
    scopes=t.groupby('scope').id.nunique();assert len(scopes)==3 and (scopes==28).all()
    return t

def main():
    t=read();lo=t[t.scope=='train27_test1'];main_ids=lo.groupby('id').correct.max().loc[lambda x:x==0].index.tolist()
    assert main_ids==['P005'],main_ids
    labels=pd.read_csv(H/'participant_labels.csv').set_index('participant_id').loc[main_ids].reset_index()
    csv('対象者と得点.csv',labels)
    picked=t[t.id.isin(main_ids)].copy();picked['誤分類率']=1-picked.acc;csv('対象者_条件別の正誤.csv',picked)
    best=picked.sort_values(['acc','n'],ascending=False).groupby(['id','scope','検証'],sort=False).head(1)
    csv('対象者_評価別の最高正解率.csv',best.sort_values(['scope','検証']))
    # Additional measurement/selection checks remain separate to keep the audit bounds unambiguous.
    extra=[]
    for f in sorted(D.glob('vad_*.npz')):
        with np.load(f) as z:
            i=list(z['person_ids']).index('P005');mask=z['test_people']==i;hit=((z['pred']==z['truth'][:,None,None,:])&mask[:,None,None,:]).sum(axis=(0,3));
            extra.append(dict(source=f.name,evaluations_per_condition=int(mask.sum()),best_correct=int(hit.max()),number_of_conditions=hit.size))
    for f in [Q/'nested_lopo_choices.csv',Q/'中F1で選択したLOPO個人結果.csv',Q/'音声のみ_学習側だけの設問選択_個人結果.csv',Q/'学習回答と尺度化の切り分け_LOPO個人結果.csv',D/'baseline_computation_lopo_cases.csv']:
        ff=pd.read_csv(f);idcol='participant' if 'participant' in ff.columns else 'id';predcol='pred' if 'pred' in ff.columns else 'prediction';ff=ff[ff[idcol]=='P005']
        assert len(ff)>0 and (ff[predcol]!=ff.truth).all();extra.append(dict(source=f.name,evaluations_per_condition=1,best_correct=0,number_of_conditions=len(ff)))
    csv('対象者_追加対照の確認.csv',extra)
    src=pd.read_csv(W/'private/source_manifest.csv').set_index('recording');r=pd.read_csv(RMAP);manifest=[]
    for pid in main_ids:
        cases=r[r.participant_id.eq(pid)].sort_values('question_id');assert cases.question_id.tolist()==['q'+str(i) for i in range(1,7)] and cases.baseline.nunique()==1
        for row in cases.itertuples():
            record=src.loc[row.answer];f=Path(record.path)
            manifest.append(copy(f,Path(pid)/'回答音声'/(pid+'_'+row.question_id+f.suffix),record.sha256))
            transcript=Path(record.transcript);assert transcript.is_file()
            manifest.append(copy(transcript,Path(pid)/'文字起こし'/(pid+'_'+row.question_id+transcript.suffix)))
        row=src.loc[cases.iloc[0].baseline];f=Path(row.path)
        manifest.append(copy(f,Path(pid)/'基準音声'/(pid+'_baseline'+f.suffix),row.sha256))
    manifest.append(copy(ROOT/'問題文.txt',Path('口頭試問_q1-q6.txt')))
    for spec,base,name in [('answer_features_168.csv','P005/回答音声特徴.csv','answers'),('baseline_features_28.csv','P005/基準音声特徴.csv','baseline')]:
        c=pd.read_csv(W/'validated_results'/spec);c=c[c.participant_id.isin(main_ids)];assert len(c)==(6 if name=='answers' else 1)*len(main_ids)
        csv(base,c)
    csv('コピー照合一覧.csv',manifest)
    ex=pd.read_csv(D/'exhaustive_final_tables/exhaustive_person_metrics.csv');ex=ex[(ex.participant_id=='P005')&(ex.scheme=='weighted_all28')]
    csv('対象者_補正と集約の全分割結果.csv',ex)
    text='''P005　継続して誤るケースの確認用データ

対象基準：直近の再採点後（全28名から決めた配点を固定）の3分類で、「特徴量の全組合せ」「基準音声補正と回答集約」「4〜6回答の全組合せ」のいずれでも、28名を1人ずつ外すLOPOで一度も正解しなかった人。該当者はP005のみ。
この基準は既存の特定の検証範囲で難しい人を拾うためのもので、陽性が将来も分類不能であること、音声に不備があること、あるいは除外すべきことを意味しない。
P005は、通常採点64点（高）、再採点後47.50点（中）。少人数の反復分割では正解例もあり、全分割・全条件で正解がないわけではない。

P005/回答音声：口頭試問6件の元WAVを同じバイト列でコピー。前処理なし。
P005/基準音声：推定に使用している基準音声1件のコピー。
P005/文字起こし：従来の分析で参照した既存の回答文字起こし6件。誤認識・フィラー省略の可能性がある。編集していない。
P005/*特徴.csv：既存の再抽出値のうち本人分。発声待ち時間 onset は録音開始から自動検出まで。モデルに入れる補正・尺度化後の値とは異なる。
口頭試問_q1-q6.txt：共通の設問本文。
対象者・条件別CSV：この検証での正解は再採点後の「中」。正解率は本人が評価された回数に対する正解回数。LOPOは1条件1回。反復分割は独立した被験者数ではない。

このフォルダのファイル名は匿名ID表記だが、音声・文字起こしの内容は元のままであり、外部公開向けの匿名化ではない。研究室内の管理範囲で使用すること。
'''
    with (OUT/'確認用フォルダの読み方.txt').open('x',encoding='utf-8') as f:f.write(text)
    with (OUT/'verification.json').open('x',encoding='utf-8') as f:json.dump(dict(ids=main_ids,answers=6,baselines=1,transcripts=6,all_copies_have_unchanged_content=True,copy_only=True),f,ensure_ascii=False,indent=2)
    print(best[['id','scope','検証','条件','correct','n','acc']].to_string(index=False))

if __name__=='__main__':main()
