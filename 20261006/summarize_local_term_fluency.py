from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from term_speech_analysis import markdown

out=Path(__file__).resolve().parent/'local_term_fluency_validation'
e=pd.read_csv(out/'term_local_features.csv')
a=pd.read_csv(out/'transcript_and_coverage_audit.csv')
s=pd.read_csv(out/'correlations_and_sensitivity.csv').set_index('feature')
# Compare both speed measures using exactly the same term occurrences and people.
g=e[e.slowdown_ratio.notna()].copy()
counts=g.groupby(['term','question_id']).participant_id.transform('nunique')
g=g[counts>=3].copy()
for f in ['seconds_per_mora','slowdown_ratio']:
    g[f+'_paired_centered']=g[f]-g.groupby(['term','question_id'])[f].transform('median')
p=g.groupby('participant_id')[['seconds_per_mora_paired_centered','slowdown_ratio_paired_centered','score']].median()
rows=[]
for f in ['seconds_per_mora_paired_centered','slowdown_ratio_paired_centered']:
    r,v=spearmanr(p[f],p.score)
    rows.append({'feature':f,'n':len(p),'occurrences':len(g),'rho':r,'p_exploratory_uncorrected':v})
paired=pd.DataFrame(rows);paired.to_csv(out/'same_sample_comparison.csv',index=False,encoding='utf-8-sig')
prev=pd.read_csv(out.parent/'term_speech_results/recording_inventory.csv')
hash_check=a.merge(prev[['response_id','wav_sha256']],on='response_id',suffixes=('_now','_previous'))
assert len(hash_check)==120 and (hash_check.wav_sha256_now==hash_check.wav_sha256_previous).all()
assert a.reference_matches_cached.all()
assert e.loc[e.local_control_count<2,'slowdown_ratio'].isna().all()
assert not e[['response_id','start_seconds','end_seconds','term']].duplicated().any()
table=[]
for key,name in [('pause_seconds_centered','専門語直前の無音'),('seconds_per_mora_centered','専門語の秒／モーラ'),('slowdown_ratio_centered','周辺語に対する減速比')]:
    r=s.loc[key];table.append({'指標':name,'人数':int(r.n_participants),'得点との相関ρ':round(r.rho,3),'未補正p':round(r.p,4),'主要6比較の補正q':round(r.q_primary6,4)})
report=f'''# 結果要約：専門語を話すときのためらいを検証

## 結論
**専門語を発する時間と得点には関連の兆候があるが、「知らない専門語だけ周辺語より遅くなる」という仮説は今回の結果では確認できなかった。** 関連がないことの証明でもない。

## 何を比較したか
同じ回答の近傍にある一般語候補と比べ、専門語の1モーラ当たり時間が何倍かを測った。例えば0.20秒／モーラを周辺語0.10秒／モーラで割ると減速比2.0（説明用数値）になる。個人の話速の影響を部分的に除く目的である。
対象は120回答。専門語の品質条件を満たす110出現のうち、比較語を確保できたのは{e.slowdown_ratio.notna().sum()}出現・{e[e.slowdown_ratio.notna()].response_id.nunique()}回答・16名。同一用語・質問を3名以上で比較できた減速比は{len(g)}出現・{len(p)}名。対象なしはゼロ点ではなく欠損とした。

## 主な結果
表は同じ専門語・質問の中央値を差し引いた後、被験者ごとの中央値を総合得点と比較したもの。

{markdown(pd.DataFrame(table))}

いずれも複数比較補正後qは0.05以上だった。秒／モーラの負の相関は「得点が高いほど専門語の発話が速い」方向である。しかし周辺語比では関連が弱く、専門語特有のためらいだけを捉えたとは言えない。

### 比較対象数を揃えた補助確認
上表の19名と15名の差だけで解釈しないため、同じ{len(g)}出現・{len(p)}名で再比較した。

{markdown(paired.round(4))}

この比較も探索的である。相関係数の差そのものの有意性は検定しておらず、話者差が原因だったと断定できない。周辺語の選び方、語の強調、境界誤差、少ない出現数も影響する。

## 測定の安定性
ポーズは音量閾値±3dB・開始時刻±40msで再計算したが、得点との有意な関連は確認できなかった。減速比は語長±80msでもρは約−0.22で、有意ではなかった。境界の変動を一部調べただけで、正しい発話区間である保証はない。
補正前の秒／モーラの相関が前回と異なるのは、今回は110出現を使い、前回の補正前指標は反復を確保した95出現に限定していたため。補正後のρ=-0.549は同じ値である。前回と今回では検定集合も違うため補正qは直接比較しない。

## 未完了の部分（重要）
- **MFAによる強制アラインメントは未実施**。既存Whisper時刻による近似である。比較語では文字数補間による境界を除いたが、ASR自体の時刻誤差は残る。
- 逐語性・誤読・言い直しは聴取未確認。文字起こしには指定したフィラー文字列が計{a.reference_filler_strings.sum()}回、ASRには計{a.asr_filler_strings.sum()}回あり、同じ記録として扱えない。これは自動文字列照合で、正しい発話回数ではない。元文字起こしにあるフィラーが正しいかも聴取確認が必要。
- 通常会話20音声には文字起こしがなく、モーラ数を使う話速補正には未使用。今回は回答内の周辺語を使った話者内比較で代替した。
- 読解後の総合点との関連であり、事前知識や用語別知識を直接検証したものではない。

## 次に行うべきこと
現段階で理解度分類器へ採用する根拠は不十分。まずlistening_audit_30.csvの語の前後を聴取し、実際の読み・言い直し・開始終了時刻を確認する。その後に境界と読みを修正した特徴で再解析する。語単位の発音の正誤をASRの誤変換から自動断定しない。

## 保存と検証
手法・全結果は [追加検証報告.md](追加検証報告.md)、測定値は [term_local_features.csv](term_local_features.csv)、全120回答の状態は [transcript_and_coverage_audit.csv](transcript_and_coverage_audit.csv)。元音声120件のSHA-256が前回と一致すること、比較語不足の減速比が欠損であること、測定行の重複がないことを確認済み。研究音声を外部送信せず、既存ファイルは変更していない。
'''
(out/'結果要約.md').write_text(report,encoding='utf-8')
print(pd.DataFrame(table).to_string(index=False));print(paired.to_string(index=False));print('coverage',e.slowdown_ratio.notna().sum(),len(g),len(p));print('checks passed')
