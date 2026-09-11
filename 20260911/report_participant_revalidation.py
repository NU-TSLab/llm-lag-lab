#!/usr/bin/env python3
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family']='Noto Serif CJK JP'

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent/'participant_level_revalidation'
LABELS=['低','中','高']
AUDIO=['response_onset_latency_seconds','internal_pause_over_0_5_per_minute','internal_speech_ratio','continuous_speech_mean_seconds','filler_per_minute']

def bh(p):
 p=np.asarray(p);o=np.argsort(p);v=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];r=np.empty(len(p));r[o]=np.minimum(v,1);return r

def main():
 a=pd.read_csv(OUT/'refined_fluency_features_120.csv');s=pd.read_csv(ROOT/'score.csv',encoding='cp932').rename(columns={'参加者ID':'participant_id','テスト点数':'score'})
 g=a.groupby('participant_id')[AUDIO].mean().reset_index().merge(s[['participant_id','score']],on='participant_id')
 rows=[]
 for c in AUDIO:
  r,p=spearmanr(g[c],g.score);rows.append({'feature':c,'spearman_rho':r,'p_unadjusted':p})
 corr=pd.DataFrame(rows);corr['bh_fdr_q_five_features']=bh(corr.p_unadjusted);corr.to_csv(OUT/'refined_feature_score_correlations.csv',index=False,encoding='utf-8-sig')
 result=json.loads((OUT/'nested_lopo_results.json').read_text());pred=pd.read_csv(OUT/'nested_lopo_participant_predictions.csv')
 methods=['text2','audio_acoustic4','fusion_acoustic4','audio_speech5','fusion_speech5'];titles=['文章＋語彙','音声4特徴','文章＋語彙＋音声4','音声4＋フィラー','文章＋語彙＋音声＋フィラー']
 fig,axes=plt.subplots(1,5,figsize=(16,3.2))
 for ax,m,title in zip(axes,methods,titles):
  cm=np.array(result['metrics'][m]['confusion_matrix']);ax.imshow(cm,cmap='Blues',vmin=0,vmax=5)
  for i in range(3):
   for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center')
  ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS);ax.set_xlabel('推定');ax.set_ylabel('正解');ax.set_title(f'{title}\nAcc={result["metrics"][m]["accuracy"]:.0%}')
 fig.tight_layout();fig.savefig(OUT/'participant_nested_lopo_confusion_matrices.png',dpi=200);plt.close(fig)
 changes=[]
 for pid in sorted(pred.participant_id.unique()):
  z=pred[pred.participant_id==pid].set_index('method');t=z.true_label.iloc[0];bt=bool(z.loc['text2','correct']);bf=bool(z.loc['fusion_acoustic4','correct'])
  changes.append({'participant_id':pid,'true_label':t,'text_prediction':z.loc['text2','prediction'],'fusion_prediction':z.loc['fusion_acoustic4','prediction'],'change':'改善' if not bt and bf else '悪化' if bt and not bf else '不変'})
 pd.DataFrame(changes).to_csv(OUT/'text_to_refined_audio_fusion_changes.csv',index=False,encoding='utf-8-sig')
 c={r['feature']:r for r in corr.to_dict('records')};m=result['metrics'];comp=result['comparisons'][0]
 report=f'''# 被験者単位の再抽出・Nested LOPO最終比較

## 目的と主評価

主評価単位を被験者とした。独立標本は20名で、各被験者の6回答から特徴を平均した。正解は`score.csv`のテスト点数クラスタ（低7名・中6名・高7名）。120回答を独立した120標本として扱っていない。

比較する主条件は、文章難易度＋専門語彙難易度、音声4特徴、両者の確率融合である。フィラーを加えた5特徴条件も補助検証した。

## 音声特徴の再抽出

音声を16 kHzモノラル化し、32 ms窓・10 ms刻みでRMSを計算した。各音声のRMS分布から適応的な閾値を作り、100 ms未満の短い音声区間を除き、150 ms未満の切れ目を結合した。120件すべてで抽出でき、数値欠損は0件だった。元音声・文字起こしはSHA-256で処理前後が同じことを確認した。

| 特徴 | 定義 | 採用理由 |
|---|---|---|
| 回答開始潜時近似 | 録音開始から最初の発話区間まで | 回答を開始するまでの想起・準備を表し得る |
| 内部0.5秒超ポーズ/分 | 最初と最後の発話の間にある0.5秒超無音数÷区間長 | 冒頭・末尾を除いた回答中のためらい・区切り |
| 内部発話率 | 最初と最後の発話間で、内部無音を除く発話割合 | 回答中に実際に話し続けた割合 |
| 連続発話区間平均 | 無音で分断されるまでの発話長の平均 | 説明の連続性・流暢さ |
| フィラー/分（補助） | 文字起こし中の保守的な「えー・えっと・うーん」等÷区間長 | 言語的なためらい。ただし音響単独ではなく文字起こし依存 |

回答開始潜時は質問音声の終了時刻が保存されていないため、録音開始を基準にした近似である。内部ポーズは先頭・末尾無音を含まない。フィラーは120件中38個、98件が0で、表記揺れや文字起こし方針の影響を受ける。

## 点数との関係

| 特徴 | Spearman ρ | 未補正p | 5特徴BH補正q |
|---|---:|---:|---:|
| 回答開始潜時近似 | {c['response_onset_latency_seconds']['spearman_rho']:.3f} | {c['response_onset_latency_seconds']['p_unadjusted']:.4f} | {c['response_onset_latency_seconds']['bh_fdr_q_five_features']:.4f} |
| 内部ポーズ/分 | {c['internal_pause_over_0_5_per_minute']['spearman_rho']:.3f} | {c['internal_pause_over_0_5_per_minute']['p_unadjusted']:.4f} | {c['internal_pause_over_0_5_per_minute']['bh_fdr_q_five_features']:.4f} |
| 内部発話率 | {c['internal_speech_ratio']['spearman_rho']:.3f} | {c['internal_speech_ratio']['p_unadjusted']:.4f} | {c['internal_speech_ratio']['bh_fdr_q_five_features']:.4f} |
| 連続発話区間平均 | {c['continuous_speech_mean_seconds']['spearman_rho']:.3f} | {c['continuous_speech_mean_seconds']['p_unadjusted']:.4f} | {c['continuous_speech_mean_seconds']['bh_fdr_q_five_features']:.4f} |
| フィラー/分 | {c['filler_per_minute']['spearman_rho']:.3f} | {c['filler_per_minute']['p_unadjusted']:.4f} | {c['filler_per_minute']['bh_fdr_q_five_features']:.4f} |

内部発話率と連続発話時間は点数と正相関、内部ポーズ頻度は負相関だった。冒頭・末尾を混ぜた以前の指標より、理解度が高い人ほど回答中の発話が連続するという解釈に整合する。ただし相関は因果を示さず、回答量、話し方、録音環境の影響を含む。

## 同一Nested LOPOによる比較

全手法で外側LOPOにより1名を完全に保留した。残り19名の内側LOPOで、テキストモデルと音声モデルそれぞれの正則化Cを`0.03, 0.1, 0.3, 1.0`から選んだ。融合は内側予測のみを使い、音声確率の重みαを0～1の0.1刻みから選んだ。中央値補完、RobustScaler、クラス重み付き多クラスロジスティック回帰を使用した。

| 手法 | Accuracy | Balanced Accuracy | Macro F1 | 混同行列（低・中・高） |
|---|---:|---:|---:|---|
| 文章＋専門語彙 | {m['text2']['accuracy']:.0%} ({m['text2']['correct']}/20) | {m['text2']['balanced_accuracy']:.3f} | {m['text2']['macro_f1']:.3f} | `{m['text2']['confusion_matrix']}` |
| 音声4特徴 | {m['audio_acoustic4']['accuracy']:.0%} ({m['audio_acoustic4']['correct']}/20) | {m['audio_acoustic4']['balanced_accuracy']:.3f} | {m['audio_acoustic4']['macro_f1']:.3f} | `{m['audio_acoustic4']['confusion_matrix']}` |
| 文章＋語彙＋音声4特徴 | **{m['fusion_acoustic4']['accuracy']:.0%} ({m['fusion_acoustic4']['correct']}/20)** | {m['fusion_acoustic4']['balanced_accuracy']:.3f} | {m['fusion_acoustic4']['macro_f1']:.3f} | `{m['fusion_acoustic4']['confusion_matrix']}` |
| 音声4特徴＋フィラー | {m['audio_speech5']['accuracy']:.0%} ({m['audio_speech5']['correct']}/20) | {m['audio_speech5']['balanced_accuracy']:.3f} | {m['audio_speech5']['macro_f1']:.3f} | `{m['audio_speech5']['confusion_matrix']}` |
| 文章＋語彙＋音声＋フィラー | {m['fusion_speech5']['accuracy']:.0%} ({m['fusion_speech5']['correct']}/20) | {m['fusion_speech5']['balanced_accuracy']:.3f} | {m['fusion_speech5']['macro_f1']:.3f} | `{m['fusion_speech5']['confusion_matrix']}` |

主比較ではテキスト50%から融合55%へ1名分改善した。個別には3名が誤りから正解、2名が正解から誤り、15名は正誤不変だった。McNemar正確検定p={comp['mcnemar_exact_p']:.3f}、参加者bootstrapによる差の95%区間は{comp['bootstrap_difference_95ci']}で0を含む。音声による一般的な改善は確認できない。

フィラーを加えると、音声単独45%から40%、融合55%から45%へ低下した。表記が疎で文字起こし依存でもあるため、現時点の提案手法にはフィラーを採用しない。

## 考察と採用判断

再抽出した音声4特徴は、以前のMFCC中心の特徴より内容を説明しやすく、相関方向も流暢さの仮説と整合した。一方、分類では音声単独45%、融合55%にとどまった。文章・語彙だけの50%との差は+5ポイントで、統計的に確定していない。

現時点の研究用主仕様は「文章難易度＋専門語彙難易度＋純音響4特徴の確率融合」とする。ただし、この仕様は今回の20名を用いた探索後の候補であり、最終性能として固定できない。以前の3音声特徴融合65%も同じ20名上の候補で、再定義した今回の55%と特徴定義が違う。再現したとはいえない。

次の確認段階では、本仕様と閾値を変更せず、新規参加者で評価する。回答開始潜時を正確に測るため、質問終了時刻を記録する。フィラーを再導入する場合は、書き起こし表記ではなく、音声と時刻が対応した統一アノテーションを作る。

## 出力

- `refined_fluency_features_120.csv`: 回答別の再抽出特徴
- `refined_fluency_by_participant.csv`: 被験者別集計
- `refined_fluency_by_question.csv`: 質問別集計
- `refined_feature_score_correlations.csv`: 点数との相関
- `nested_lopo_participant_predictions.csv`: 全手法の外側LOPO予測
- `nested_lopo_results.json`: 指標、混同行列、対応比較
- `nested_lopo_selected_parameters.csv`: 各外側foldで内側選択したC・α
- `text_to_refined_audio_fusion_changes.csv`: 改善・悪化した参加者
- `participant_nested_lopo_confusion_matrices.png`: 混同行列画像
'''
 (OUT/'被験者単位_再抽出と3手法比較報告.md').write_text(report,encoding='utf-8')
 print('report written')

if __name__=='__main__':main()
