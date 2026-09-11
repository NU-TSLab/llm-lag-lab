from pathlib import Path
import json
from collections import Counter
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from score_correlation_logistic import OUT, LABELS

def table(d):
    def f(v):
        return f'{v:.4f}' if isinstance(v,float) else str(v)
    return '\n'.join(['| '+' | '.join(d.columns)+' |','| '+' | '.join(['---']*len(d.columns))+' |']+['| '+' | '.join(f(v) for v in row)+' |' for row in d.itertuples(index=False,name=None)])

def main():
    r=json.loads((OUT/'results.json').read_text());c=pd.read_csv(OUT/'participant_score_correlations.csv');sel=pd.read_csv(OUT/'final_selected_features.csv')
    folds=json.loads((OUT/'outer_fold_selections.json').read_text())
    freq=Counter(f for row in folds for f in row['features'])
    pd.DataFrame(freq.most_common(),columns=['feature','selected_outer_folds']).to_csv(OUT/'feature_selection_stability.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,unit,total in zip(axes,['answer','participant'],[120,20]):
        cm=r[unit]['confusion_matrix'];ax.imshow(cm,cmap='Blues');ax.set_xticks(range(3),['Low','Mid','High']);ax.set_yticks(range(3),['Low','Mid','High']);ax.set_xlabel('Predicted');ax.set_ylabel('True');ax.set_title(f'{unit} (n={total}), acc={r[unit]["accuracy"]:.1%}')
        for i in range(3):
            for j in range(3): ax.text(j,i,str(cm[i][j]),ha='center',va='center')
    fig.tight_layout();fig.savefig(OUT/'nested_lopo_confusion_matrices.png',dpi=180);plt.close(fig)
    ans=pd.read_csv(OUT/'nested_lopo_answer_predictions_120.csv');part=pd.read_csv(OUT/'nested_lopo_participant_predictions_20.csv')
    fixed=pd.read_csv(OUT/'fixed_k_exploratory_comparison.csv')
    text=f'''# 音声特徴とテスト点数の相関・ロジスティック回帰評価

## 結果

音声特徴量120件とscore.csvの20名をIDで照合した。被験者ごとの6回答平均を使った相関では、最大絶対Spearman相関は{c.abs_rho.max():.3f}だった。一方、{len(c)}特徴の多重比較をBH法で調整するとFDR q<0.05は{int((c.bh_fdr_q<.05).sum())}件である。「相関が大きい探索候補」として選択しており、母集団でも相関が確立したという意味ではない。

特徴選択を含むNested LOPOによる回答単位正解率は **{r['answer']['accuracy']:.2%}（{int((ans.true_label==ans.predicted_label).sum())}/120）**、6回答の確率平均による被験者単位正解率は **{r['participant']['accuracy']:.2%}（{int((part.true_label==part.predicted_label).sum())}/20）** だった。多数派ラベルを常に答える被験者単位基準は{r['majority_participant_accuracy']:.0%}。

## 相関の方法

1. score.csvをCP932で読み込み、参加者IDを照合した。20名は全員一致し、各6回答ある。
2. 点数と比較する単位を被験者にそろえた。120行へ同じ点数を6回付与して独立標本数120として検定することはしない。
3. 音声特徴は各被験者の6回答平均、目的変数は元のテスト点数。Spearman順位相関を主とし、Pearson相関も保存した。
4. 文字起こし由来3列、ID・サンプリングレート、DCオフセット・検出閾値は候補から除外。前回報告でフレーム位置の問題を確認したHNR近似とLPCフォルマントも分類候補から除外した。
5. 欠損は相関ごとに除外し、n_participantsを記録。多重比較は全候補のSpearman p値にBH補正した。

上位10特徴（全20名での探索結果）:

{table(c.head(10)[['feature','spearman_rho','pearson_r','n_participants','bh_fdr_q']])}

正の相関は値が大きい人ほど点数が高い傾向、負の相関は逆の傾向を示す。MFCCやその差分は発音・音色・録音条件を含むため、相関を理解度の因果的な指標とは解釈できない。二次差分の中央値などは数値が非常に小さくなり得るため、新規データで抽出安定性を確認する必要がある。

## モデルと漏洩を避けた評価

- 正解はscore.csvの「クラスタ」列（低・中・高）。新たな点数閾値は設けていない。
- 1回答を1学習行とし、その被験者のラベルを付与した。回答独自の正解理解度は存在しないため、回答評価は被験者ラベルとの一致率である。
- 分類器はL2正則化の多クラスLogisticRegression。C=1固定、lbfgs、最大2000反復。
- 外側LOPO: 1名の6回答を評価用に保留、19名114回答で学習。
- 内側LOPO: その19名のうち1名を保留し、18名の特徴平均と点数で相関順位を毎回計算。
- 絶対Spearman相関の大きい順に選び、既選択特徴との絶対相関が0.90以上の重複候補を除外。1～10特徴を比較。
- 内側の被験者正解数が最大の特徴数を選択。同点では回答正解率、さらに同点では少ない特徴数を優先した。
- 中央値補完と標準化は各学習集合だけでfitした。外側評価者の点数・音声は特徴選択や標準化に使用していない。
- 外側で選んだ特徴数の内訳: {dict(sorted(Counter(row['k'] for row in folds).items()))}。
- 6回答の各クラス確率を算術平均し、最大クラスを被験者の最終推定とした。1音声の推定はその音声の最大確率クラス。

## 評価指標

| 単位 | 正解率 | Balanced accuracy | Macro F1 | 正解率の95%区間 |
|---|---|---|---|---|
| 回答120件 | {r['answer']['accuracy']:.3f} | {r['answer']['balanced_accuracy']:.3f} | {r['answer']['macro_f1']:.3f} | {r['answer']['participant_cluster_bootstrap_95ci']} |
| 被験者20名 | {r['participant']['accuracy']:.3f} | {r['participant']['balanced_accuracy']:.3f} | {r['participant']['macro_f1']:.3f} | {r['participant']['bootstrap_95ci']} |

信頼区間は被験者を単位とする10,000回bootstrapのpercentile区間。保存した予測の不確かさを示し、各再標本でモデルを再学習した区間ではない。20名なので精度の変動が大きい。

混同行列は行=正解、列=推定、順序=低・中・高。

回答単位:

{table(pd.read_csv(OUT/'answer_confusion_matrix.csv'))}

被験者単位:

{table(pd.read_csv(OUT/'participant_confusion_matrix.csv'))}

## 特徴数1～10の参考比較

{table(fixed)}

この表は外側学習データ内で特徴選択する固定kのLOPO比較である。表を見て最大精度のkを選ぶと探索になる。主結果は上記の内側検証でkを選んだNested LOPO結果を用いる。

## 最終保存モデルと入力音声推定

最終モデルは20名全体を使う内部LOPOで{r['final_model']['k']}特徴を選び、120回答で再学習して保存した。この全データ学習モデルの学習時正解率は評価精度として報告していない。

{table(sel[['feature','spearman_rho','bh_fdr_q']])}

リポジトリルートで以下を実行すると、新しい音声の特徴を抽出し、低・中・高とそのクラス確率をJSON表示できる。

```bash
./rakuten-env/bin/python 20260911/predict_audio_understanding.py /absolute/path/to/input.wav
```

文字起こしは不要。基準音声も不要。出力確率は独立した校正評価をしておらず、正答確率の保証値ではない。既存120音声をこの最終モデルへ入れると学習済み音声の再推定になり、未知データ評価にはならない。再現用の学習スクリプトは`20260911/score_correlation_logistic.py`。

## 考察

今回の正解率は多数派基準35%を下回った。被験者単位では中理解度6名を1名も正解できず、低・高も各7名中2名にとどまった。したがって、この7特徴モデルを実用可能な理解度推定器とは判断できない。

強い相関のある少数特徴を用いて推定するという条件は実現できた。ただし、全特徴の有意性補正では5%基準を満たす特徴がないため、新規被験者で相関の符号と大きさの再現を確認することが必要である。相関が強くても3クラス境界を分離できるとは限らない。

相関は被験者ごとの6回答平均で計算した一方、分類器の学習入力は各回答である。平均化で見えた関係が個々の回答では弱い可能性がある。また、472候補に対して独立被験者20名と少ないため、相関順位と選択特徴が学習対象者によって変わる。`feature_selection_stability.csv`に外側20分割での選択頻度を保存した。少なくとも本データでは「全員を見たときの強い相関」だけを根拠に高精度を期待できないことが確認された。原因の因果的特定までは行っていない。

点数が参加者単位であることから、単独回答の不回答・短い発話とラベルの不整合は残る。6回答平均による評価と単独音声評価の違いには、このラベル単位の影響も含まれる。音声追加による改善を主張するには、同じ被験者分割でテキスト手法と比較する別評価が必要。本実験は音声単独モデルの検証であり、テキスト融合は実施していない。

これまで同じ20名を繰り返し探索しているため、今回のNested LOPOも完全な外部検証ではない。固定した最終モデルを新規参加者に適用することで、汎化性能を確認する。
'''
    (OUT/'相関とロジスティック回帰の検証報告.md').write_text(text,encoding='utf-8')

if __name__=='__main__': main()
