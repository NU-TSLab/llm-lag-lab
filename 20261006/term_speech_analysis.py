from pathlib import Path
import json, re, hashlib, sys
import numpy as np
import pandas as pd
import librosa
from scipy.stats import spearmanr, wilcoxon

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent/'term_speech_results'
TERMS={'ペロブスカイト':'ペロブスカイト','太陽電池':'タイヨウデンチ','シリコン':'シリコン','電子輸送層':'デンシユソウソウ','正孔輸送層':'セイコウユソウソウ','正孔':'セイコウ','誘電率':'ユウデンリツ','メチルアンモニウム':'メチルアンモニウム','水素結合':'スイソケツゴウ','ヒステリシス':'ヒステリシス','イオン':'イオン','酸化':'サンカ','スズ':'スズ','鉛':'ナマリ','変換効率':'ヘンカンコウリツ','バンドギャップ':'バンドギャップ','再結合':'サイケツゴウ','光吸収':'ヒカリキュウシュウ'}
def norm(s):return re.sub(r'[^a-z0-9ぁ-んァ-ヶ一-龥ー]','',s.lower())
def mora(s):return len(re.sub('[ァィゥェォャュョ]','',s))
def markdown(df):
    return '\n'.join(['| '+' | '.join(df.columns)+' |','| '+' | '.join(['---']*len(df.columns))+' |']+['| '+' | '.join(str(v) for v in row)+' |' for row in df.itertuples(index=False,name=None)])
def metrics(y,sr,start,end,active,f0):
    a=max(0,int(start/.01));b=min(len(active),int(end/.01))
    pre=active[max(0,a-100):a];pause=0
    for v in pre[::-1]:
        if v:break
        pause+=.01
    z=f0[a:b];z=z[np.isfinite(z)]
    spread=float(12*np.log2(np.percentile(z,90)/np.percentile(z,10))) if len(z)>=5 else np.nan
    return {'pre_silence_capped_1s':pause,'within_inactive_ratio':float(1-active[a:b].mean()) if b>a else np.nan,'f0_range_semitones':spread}
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    scores=pd.read_csv(ROOT/'score.csv',encoding='cp932').rename(columns={'参加者ID':'participant_id','テスト点数':'score','クラスタ':'label'})
    rows=[];inventory=[];controls=[]
    paths=[] if '--summarize-only' in sys.argv else sorted((ROOT/'audio_inputs').glob('*_q[1-6].wav'))
    for no,path in enumerate(paths,1):
        jp=ROOT/'20260803/audio_pipeline/step1_outputs_large_v3'/f'{path.stem}.word_timestamps.json'
        if not jp.exists():continue
        data=json.loads(jp.read_text());units=data['word_units'];chars='';mapping=[]
        for i,u in enumerate(units):
            t=norm(u['word']);chars+=t;mapping.extend([i]*len(t))
        reference=norm(path.with_suffix('.txt').read_text(encoding='utf-8-sig'))
        pid,q=path.stem.rsplit('_',1)
        y,sr=librosa.load(path,sr=16000)
        rms=librosa.feature.rms(y=y,frame_length=512,hop_length=160)[0];db=20*np.log10(rms+1e-10)
        threshold=max(np.percentile(db,10)+.35*(np.percentile(db,90)-np.percentile(db,10)),db.max()-30)
        active=db>threshold
        f0,voiced,_=librosa.pyin(y,fmin=60,fmax=500,sr=sr,frame_length=1024,hop_length=160)
        accepted=[]
        for term,reading in sorted(TERMS.items(),key=lambda x:-len(x[0])):
            for match in re.finditer(re.escape(norm(term)),chars):
                i,j=mapping[match.start()],mapping[match.end()-1]
                if any(not(j<ii or i>jj) for ii,jj in accepted):continue
                a,b=float(units[i]['start']),float(units[j]['end']);dur=b-a
                boundary=(match.start()==0 or mapping[match.start()-1]!=i) and (match.end()==len(mapping) or mapping[match.end()]!=j)
                confidence=np.mean([u.get('probability',np.nan) for u in units[i:j+1]])
                ok=boundary and dur>=.08 and dur<=8 and term in reference and confidence>=.8
                accepted.append((i,j))
                rows.append({'participant_id':pid,'question_id':q,'response_id':path.stem,'term':term,'reading':reading,'start_seconds':a,'end_seconds':b,'duration_seconds':dur,'seconds_per_mora':dur/mora(reading),'asr_probability':confidence,'exact_unit_boundaries':boundary,'analysis_eligible':ok,**metrics(y,sr,a,b,active,f0)})
        for w in data['morphological_words']:
            a,b=w['start'],w['end']
            if b-a<.08 or w.get('probability',0)<.8:continue
            if any(not(b<=r['start_seconds'] or a>=r['end_seconds']) for r in rows if r['response_id']==path.stem):continue
            if w.get('pos') not in ['NOUN','VERB','ADJ']:continue
            controls.append({'participant_id':pid,'response_id':path.stem,'word':w['word'],**metrics(y,sr,a,b,active,f0)})
        inventory.append({'response_id':path.stem,'participant_id':pid,'question_id':q,'wav_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'timestamp_source':str(jp.relative_to(ROOT)),'reference_matches':sum(reference.count(t) for t in TERMS),'asr_cer':data.get('character_error_rate'),'duration_seconds':len(y)/sr})
        print(f'{no}/120 {path.stem}',flush=True)
    if '--summarize-only' in sys.argv:
        d=pd.read_csv(OUT/'term_occurrences.csv');c=pd.read_csv(OUT/'non_target_word_controls.csv');inventory=pd.read_csv(OUT/'recording_inventory.csv').to_dict('records')
    else:
        d=pd.DataFrame(rows).merge(scores,on='participant_id',validate='many_to_one');c=pd.DataFrame(controls)
    d.to_csv(OUT/'term_occurrences.csv',index=False,encoding='utf-8-sig');c.to_csv(OUT/'non_target_word_controls.csv',index=False,encoding='utf-8-sig');pd.DataFrame(inventory).to_csv(OUT/'recording_inventory.csv',index=False,encoding='utf-8-sig')
    g=d[d.analysis_eligible].copy();features=['pre_silence_capped_1s','seconds_per_mora','within_inactive_ratio','f0_range_semitones']
    # Compare the same term/question, then aggregate to independent participants.
    counts=g.groupby(['term','question_id']).participant_id.transform('nunique');g=g[counts>=3].copy()
    for f in features:g[f+'_term_centered']=g[f]-g.groupby(['term','question_id'])[f].transform('median')
    participant=g.groupby('participant_id')[[*features,*[f+'_term_centered' for f in features]]].median().reset_index().merge(scores,on='participant_id')
    participant.to_csv(OUT/'participant_features.csv',index=False,encoding='utf-8-sig')
    stats=[]
    for f in [*features,*[f+'_term_centered' for f in features]]:
        z=participant[[f,'score']].dropna();r,p=spearmanr(z[f],z.score);stats.append({'feature':f,'n_participants':len(z),'spearman_rho':r,'p_uncorrected':p})
    stat=pd.DataFrame(stats);order=np.argsort(stat.p_uncorrected);p=stat.p_uncorrected.to_numpy()[order];adj=np.minimum.accumulate((p*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];stat['bh_q']=np.nan;stat.loc[order,'bh_q']=np.minimum(adj,1);stat.to_csv(OUT/'score_correlations.csv',index=False,encoding='utf-8-sig')
    pair=[]
    for f in ['pre_silence_capped_1s','within_inactive_ratio','f0_range_semitones']:
        a=d[d.analysis_eligible].groupby('participant_id')[f].median();b=c.groupby('participant_id')[f].median();z=pd.concat([a.rename('term'),b.rename('control')],axis=1).dropna();p=wilcoxon(z.term,z.control).pvalue if (z.term!=z.control).any() else 1
        pair.append({'feature':f,'n':len(z),'term_median':z.term.median(),'control_median':z.control.median(),'paired_p_uncorrected':p})
    pd.DataFrame(pair).to_csv(OUT/'term_control_comparison.csv',index=False,encoding='utf-8-sig')
    d[d.analysis_eligible].groupby('label')[features].median().to_csv(OUT/'class_medians.csv',encoding='utf-8-sig')
    d.sort_values(['analysis_eligible','asr_probability']).head(30).to_csv(OUT/'boundary_audit_30.csv',index=False,encoding='utf-8-sig')
    report=f'''# 専門語周辺の音声探索分析

対象はaudio_inputs直下の{len(inventory)}回答。基準音声は今回の局所分析には使わず、同一話者の回答内の非対象語を対照とした。既存Whisper large-v3の単語時刻を再利用し、実音声をlibrosaで測定した。外部へ研究データを送信していない。

## 測定と対象

対象用語はペロブスカイト関連18語を事前に指定。ASR文字列完全一致、単語単位境界一致、元文字起こしにも存在、平均ASR確率0.8以上、長さ0.08～8秒を分析候補とした。ASR誤記を本当の誤発音として数えていない。専門語出現{len(d)}件、条件を満たす{int(d.analysis_eligible.sum())}件。同一語・同一質問を3名以上が発した比較対象は{len(g)}件・{len(participant)}名。

直前無音は音量閾値で求め最大1秒。語内非活動率は音量閾値以下のフレーム比率で、無声子音も含むため「ためらい率」ではない。話速は手で指定した標準読みのモーラ数で発話時間を割った近似値。F0はpYIN（60～500Hz）で抽出し90–10百分位の幅を半音に変換。幅が大きいことは発音が悪いことを意味しない。

## 得点との関係

120回答を独立標本とせず、被験者中央値とscore.csvの総合点のSpearman相関を算出。term_centeredは同じ用語・同じ質問の中央値を差し引いた探索的補正。8検定にBH補正を適用。

{markdown(stat)}

## 同一話者の非対象語との比較

対照は対象語リスト以外の名詞・動詞・形容詞。一般語である保証はなく、語長・文中位置は未マッチ。p値は未補正で補助的に扱う。

{markdown(pd.DataFrame(pair))}

## 解釈の限界

専門語ごとの知識ラベル・設問別正誤はこの分析に用いていない。読解後の総合点との関連であり事前知識の測定ではない。専門語を使わなかった回答はゼロ点として埋めず対象外とし、出現選択の偏りがある。MFAによる強制アラインメントと聴取監査は未実施。ASR時刻は概算で、元WAVとの同一性を保証する当時のハッシュは今回照合していない。発音の正誤・イントネーションの正誤・言い直し回数は未判定。境界監査用30件をCSVに出力した。

現段階は仮説の探索分析であり、知っている人ほど正しく滑らかに発音するという因果関係の証明ではない。次は境界の聴取確認と設問別正誤との対応付けを行う必要がある。

## 今回の結果から言えること

- 同一専門語・同一質問の差を調整した1モーラ当たり発話時間と総合得点には負の相関があった（ρ=-0.549、未補正p=0.0149）。得点が高い人ほど専門語を短い時間で発したという仮説に沿う兆候である。ただし8検定のBH補正後はq=0.119であり、有意水準0.05では有意でない。普段から速く話す個人差も除去しておらず、「専門語を知っているため速い」とは結論できない。
- 同じ補正後の直前無音はρ=-0.005、語内非活動率はρ=-0.317、F0変動幅はρ=0.203で、いずれも補正後に有意な関連はなかった。「知らないと直前で迷う」「イントネーションが乱れる」は今回の測定だけでは確認できない。差がないことを証明したわけでもない。
- 専門語は非対象語よりF0変動幅の中央値が大きかった（3.70対2.26半音）。しかし専門語の方が長いことや、強調・文中位置でも変わる。非対象語との違いを、知識不足による乱れと解釈してはいけない。
- 抽出条件を満たしたのは120回答中56回答の110出現である。18語のうち実際に条件を満たしたのは12語。相関分析に使える同一語・質問の反復を確保した95出現を19名に集約した。専門語が検出できない回答を「知らない」と判定していない。語彙の表記揺れやASRの取りこぼしもあり、全発話の専門語を網羅した解析ではない。
- 各被験者の対象出現数は1～17件と異なり、少数発話の人では中央値が不安定である。結果は新しい理解度分類器の精度評価ではなく、専門語周辺の音声と総合得点の探索的関連分析である。

## 次に必要な確認

1. boundary_audit_30.csvのresponse_idに対応するaudio_inputs内のWAVを、start_seconds～end_secondsの前後約1秒も含めて聴取し、時刻と語の一致を確認する。このCSVは疑わしい出現を優先した監査用で、全体から無作為抽出した精度評価標本ではない。実際の誤読・言い直しもここで記録する。
2. 話速が有力かを見るには、同じ人の一般語についても読みとモーラ数を確認し、専門語の発話時間との差を比較する。今回の非対象語対照ではモーラ数未確定のため話速比較は実施していない。normal内の基準音声による話速補正も未実施である。
3. 語の長さ・文中位置を合わせた対照と、実際の設問別正誤が入手できれば照合する。総合点しかない場合は「総合理解度との関連」に限定して報告する。真の事前知識量を確認するには読解前の独立した測定が必要である。

## 保存ファイルと実行

- term_occurrences.csv：検出した114出現。analysis_eligibleが分析候補フラグ。start_seconds/end_secondsが音声内の時刻。
- participant_features.csv：同一語・質問を3名以上が発した部分から集約した被験者別特徴と得点。
- score_correlations.csv：相関係数、未補正p値、BH補正q値。
- non_target_word_controls.csv / term_control_comparison.csv：非対象語の測定値と話者内比較。
- recording_inventory.csv：処理した120音声とSHA-256、利用した時刻JSONの所在。
- boundary_audit_30.csv：聴取確認用の30出現。
- class_medians.csv：参考値。出現単位でクラス内中央値を求めたもので、参加者を等重みした評価ではない。

解析スクリプトは ../term_speech_analysis.py。作業ディレクトリから `./rakuten-env/bin/python 20261006/term_speech_analysis.py` で再測定、`--summarize-only` で保存CSVから統計と報告書のみ再生成できる。既存音声・文字起こしは変更していない。librosaとローカルの既存Whisper時刻を使用し、MFA・Praatによる解析は今回は行っていない。
'''
    (OUT/'解析結果と考察.md').write_text(report,encoding='utf-8');print(stat.to_string(index=False));print('eligible',len(d),d.analysis_eligible.sum(),len(g))
if __name__=='__main__':main()
