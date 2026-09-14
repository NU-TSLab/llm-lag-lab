from pathlib import Path
from collections import Counter
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams['font.family']='Noto Sans CJK JP'

ROOT=Path('/home/ts-lab/LLM/LLM_Main')
OUT=ROOT/'20260914'/'audio_feature_combination_search'

def main():
    s=pd.read_csv(OUT/'nested_lopo_summary.csv')
    f=pd.read_csv(OUT/'nested_lopo_fold_details.csv')
    # The first 4*20 rows are fixed representations; last 20 are representation selection.
    f['evaluation_type']=['fixed_representation']*80+['nested_representation_selection']*20
    f.to_csv(OUT/'nested_lopo_fold_details.csv',index=False,encoding='utf-8-sig')
    # The user requested the highest accuracy; Macro F1 is shown alongside it.
    best=s.iloc[:-1].sort_values(['accuracy','macro_f1'],ascending=False).iloc[0]
    fixed=f[(f.evaluation_type=='fixed_representation')&(f.representation==best.method)]
    cnt=Counter(x for v in fixed.selected_features for x in v.split(';'))
    stab=pd.DataFrame(cnt.most_common(),columns=['feature','selected_outer_folds'])
    stab.to_csv(OUT/'feature_selection_stability.csv',index=False,encoding='utf-8-sig')
    beam=pd.read_csv(OUT/'exploratory_beam_search_by_k.csv')
    fig,ax=plt.subplots(1,2,figsize=(10,4.1))
    sns.barplot(data=s,x='accuracy',y='method',ax=ax[0],color='#4C78A8')
    ax[0].axvline(.35,color='gray',ls='--',label='多数派基準 35%'); ax[0].set_xlim(0,1.03); ax[0].set_title('完全Nested LOPO（未知被験者）'); ax[0].legend(fontsize=8)
    ax[1].plot(beam.k,beam.accuracy,marker='o',color='#E45756'); ax[1].set_ylim(0,1.03); ax[1].set_xticks(beam.k); ax[1].set_xlabel('特徴数'); ax[1].set_ylabel('Accuracy'); ax[1].set_title('全20名を見た探索値（選択バイアスあり）')
    fig.tight_layout(); fig.savefig(OUT/'accuracy_comparison.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    labels=['低','中','高']; fig,axes=plt.subplots(1,4,figsize=(13,3.2))
    for ax,row in zip(axes,s.iloc[:4].itertuples()):
        cm=json.loads(row.confusion_matrix); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',cbar=False,ax=ax,xticklabels=labels,yticklabels=labels)
        ax.set_title(f'{row.method}\nAcc={row.accuracy:.0%}',fontsize=9); ax.set_xlabel('推定'); ax.set_ylabel('正解')
    fig.tight_layout(); fig.savefig(OUT/'nested_lopo_confusion_matrices.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    b=beam.sort_values(['accuracy','macro_f1','k'],ascending=[False,False,True]).iloc[0]
    rows='\n'.join(f"| {r.method} | {r.accuracy:.0%} | {r.balanced_accuracy:.1%} | {r.macro_f1:.3f} |" for r in s.itertuples())
    st='\n'.join(f"| {r.feature} | {r.selected_outer_folds}/20 |" for r in stab.head(10).itertuples())
    report=f'''# 音声特徴量の組合せ探索・被験者単位評価

## 結論

2つのCSVから抽出済みの音響特徴を使い、低・中・高を被験者単位で推定した。**未知被験者を完全に分離した完全Nested LOPOの最高正解率は30%（6/20）**で、回答6件の中央値を使う条件だった。多数派クラスを常に出す基準35%（7/20）を超えず、今回の20名から汎化する音声特徴の組合せは確認できなかった。

一方、20名全体の正解を見ながら組合せを最適化する探索では、次の6特徴で100%（20/20）になった。

- `logmel16_std`
- `mfcc7_min`
- `mfcc_delta11_median`
- `mfcc2_max`
- `mfcc_delta3_median`
- `voiced_frame_ratio`

ただし、これは同じ20名を特徴選択と評価の両方に使った**強い選択バイアスを含む探索値**である。新規被験者に対する100%ではなく、研究の最終精度としては報告できない。

## 実施条件

- 正解ラベル: `score.csv`の低7名・中6名・高7名。
- 入力: 回答音声120件（各被験者6件）と通常音声20件。
- 候補: 共通する数値特徴から、文字起こし由来、処理用・定数列、既報で測定不安定だったHNR/フォルマント近似を除外した音響特徴。
- 表現: 6回答の平均、6回答の中央値、回答平均－通常音声、回答平均と通常音声差の併用。
- 特徴数: 1、2、3、5、7、10。
- 分類器: クラス重み付き多クラスロジスティック回帰、線形SVM、順序を数値化したRidge。正則化3条件を比較。
- 主評価: 外側LOPOで1名を完全保留し、内側LOPOだけで特徴順位・特徴数・モデルを決定。選択基準はMacro F1、次にAccuracy。
- 探索評価: 全特徴を単変量スクリーニング後、上位60特徴に対する幅30のビーム探索。全組合せの数学的総当たりではないが、1～10特徴の有力組合せを広く探索した。

## 完全Nested LOPOの結果

| 音声表現 | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
{rows}

回答の中央値が平均より良かったのは、一部質問の極端に長い沈黙や短い回答の影響を抑えた可能性がある。ただし30%と低く、このデータだけから効果を確定できない。通常音声との差分は25%、平均と差分の併用は15%で、通常音声による話者補正は改善しなかった。

![精度比較](accuracy_comparison.png)

![混同行列](nested_lopo_confusion_matrices.png)

## 探索値の変化

全20名を見た探索では、1特徴65%、2特徴80%、3特徴85%、4～5特徴95%、6特徴100%となった。特徴を増やすほど同じ20名へ合わせ込めることを示している。しかしNested LOPOとの差が70ポイントあるため、主因は一般化性能ではなく、多数の候補から同一データへ最適化したことだと判断する。

探索上の最小100%構成（{int(b.k)}特徴）: `{b.features.replace(';','`, `')}`

## 特徴選択の安定性

最良だった中央値条件でも、外側20分割で選ばれた特徴セットは{fixed.selected_features.nunique()}種類あり、固定された組合せには収束しなかった。頻度上位は次の通り。

| 特徴 | 選択回数 |
|---|---:|
{st}

この不安定さは、独立被験者20名に対し候補特徴が多いこと、MFCC・log-melが声質や録音条件も捉えること、中クラスの音響分布が低・高と重なることと整合する。完全Nested LOPOの混同行列では、どの表現も中理解度6名を0～1名しか正解できなかった。

## 人工増量を使わなかった理由

過去の人工増量データは旧7特徴の列体系で、今回の包括特徴とは対応しない。欠けた特徴を補完して混合すると、増量の効果と欠損・抽出法の差を区別できない。また、同一人物の加工音声は独立参加者を増やさない。今回は実測データによる基準を優先した。人工増量を検証する場合は、元音声を加工して今回と同じ全特徴を再抽出し、外側評価者由来の原音・加工音を学習から全除外する必要がある。

## 研究上の判断

現時点で採用できる結論は「音声特徴だけでは未知被験者の低・中・高を安定分類できなかった」である。100%構成を固定候補として新規参加者へ一度だけ適用すれば、この6特徴が再現するかを検証できる。再現しなければ棄却する。音声は単独分類より、テキストが曖昧な被験者だけを補助する用途で評価する方が妥当である。

## 出力ファイル

- `nested_lopo_summary.csv`: 表現別の厳密評価
- `participant_predictions.csv`: 20名全員の推定結果
- `nested_lopo_fold_details.csv`: 各外側分割の特徴・モデル
- `feature_selection_stability.csv`: 特徴選択頻度
- `exploratory_beam_search_by_k.csv`: 選択バイアス込み探索値
- `results.json`: 条件と最良候補
- `search_audio_feature_combinations.py`: 再現用コード
'''
    (OUT/'音声特徴量組合せ探索_結果と考察.md').write_text(report,encoding='utf-8')
    print('best strict',best.method,best.accuracy,best.macro_f1)
    print('fixed unique',fixed.selected_features.nunique()); print(stab.head(10).to_string(index=False))

if __name__=='__main__': main()
