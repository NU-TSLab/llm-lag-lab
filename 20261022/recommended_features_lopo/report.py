from pathlib import Path
import json
import pandas as pd
from scipy.stats import binomtest
OUT=Path(__file__).resolve().parent
m=pd.read_csv(OUT/'metrics.csv');p=pd.read_csv(OUT/'participant_predictions.csv');s=pd.read_csv(OUT/'feature_selections.csv');sub=pd.read_csv(OUT/'pooled_subgroup_metrics.csv')
names={'legacy3':'従来3特徴（開始潜時・発話割合・連続時間）','core2':'発話割合＋連続時間','core3_pause':'上記2特徴＋ポーズ平均時間','core4':'上記3特徴＋音量標準偏差','nested_select':'4候補から学習側で組合せを選択'}
ja={'internal_speech_ratio':'内部発話割合','continuous_speech_mean_seconds':'連続発話時間','pause_mean':'内部ポーズ平均時間','rms_sd':'音量標準偏差'}
def table(h,rs):return '\n'.join(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |']+['| '+' | '.join(map(str,row))+' |' for row in rs])
tables=''
for cohort in ['旧20名','合計28名']:
 for mode,label in [('audio','音声のみ'),('text_audio','テキスト＋音声（暫定）')]:
  g=m[(m.cohort==cohort)&(m['mode']==mode)].set_index('method')
  tables+=f'\n### {cohort}：{label}\n\n'+table(['条件','正解数','Accuracy','Macro-F1','中Recall'],[[names[k],f'{int(g.loc[k,"correct"])}/{int(g.loc[k,"n"])}',f'{g.loc[k,"accuracy"]:.1%}',f'{g.loc[k,"macro_f1"]:.3f}',f'{g.loc[k,"middle_recall"]:.1%}'] for k in names])+'\n'
freq=[]
for (cohort,mode),g in s.groupby(['cohort','mode']):
 for f in ja:
  count=int(g.features.map(lambda x:f in x.split('|')).sum());freq.append(dict(cohort=cohort,mode=mode,feature=f,feature_ja=ja[f],count=count,total=len(g)))
pd.DataFrame(freq).to_csv(OUT/'feature_selection_frequency.csv',index=False,encoding='utf-8-sig')
tests=[]
for (cohort,mode),g in p.groupby(['cohort','mode']):
 base=g[g.method=='legacy3'].set_index('participant_id');other=g[g.method=='nested_select'].set_index('participant_id').loc[base.index]
 a=base.true_label.eq(base.predicted_label);b=other.true_label.eq(other.predicted_label)
 better=int((~a&b).sum());worse=int((a&~b).sum())
 tests.append(dict(cohort=cohort,mode=mode,improved=better,worsened=worse,exact_p=binomtest(better,better+worse,.5).pvalue if better+worse else 1.))
pd.DataFrame(tests).to_csv(OUT/'nested_vs_legacy_paired_tests.csv',index=False,encoding='utf-8-sig')
ft=table(['対象','モデル','特徴','選択回数'],[[r['cohort'],r['mode'],r['feature_ja'],f"{r['count']}/{r['total']}"] for r in freq])
st=table(['方式','モデル','対象','正解数','Accuracy'],[[names[r.method],r['mode'],r.source_cohort,f'{r.correct}/{r.n}',f'{r.accuracy:.1%}'] for _,r in sub[sub.method.isin(['legacy3','nested_select'])].iterrows()])
cmtext=''
for _,r in m[m.method.isin(['legacy3','nested_select'])].iterrows():
 cm=json.loads(r.confusion_matrix)
 cmtext+=f'\n{r.cohort}・{r["mode"]}・{names[r.method]}\n\n'+table(['正解＼予測','低','中','高'],[[z,*cm[i]] for i,z in enumerate(['低','中','高'])])+'\n'
report='''# 推奨音声特徴によるLOPO再検証：旧20名・合計28名

## 方法

主評価は被験者単位。旧20名120回答では19名で学習し除外した1名を評価、合計28名168回答では27名で学習し1名を評価した。被験者ごとの全6回答を同時に除外。1回答を独立した被験者として分割しない。

候補は内部発話割合、連続発話時間、内部ポーズ平均時間、音量の標準偏差（全録音フレームRMS）の4つ。説明中の停滞・持続性を主軸に、ポーズは情報重複、音量は録音条件への依存を確認する追加候補とした。開始潜時は録音開始位置の影響、新8名での未再現を考慮して新候補から除き、従来3特徴の比較条件だけに含めた。相関順位を根拠に最適と断定した選定ではない。

4固定条件に加え、4特徴の空集合以外の全15組合せを内側LOPOで比較する方式を実施。外側の評価者は内側の学習・検証のどちらにも含めない。選択順序は内側Macro-F1、Accuracy、中Recall、特徴数が少ない方、固定された組合せ順。選択後は外側学習者全員で学習し直して評価者に適用した。分類器は多クラスロジスティック回帰C=0.1、L2、balancedに固定し、今回はCや閾値を探索していない。

基準音声との相対差の安定化定数、質問別中央値、欠損補完・RobustScalerは、外側だけでなく各内側分割でも学習者だけで算出した。外側20名では内側18名、外側28名では内側26名で各内側モデルを学習。前回保存した全員補正済み特徴をそのまま学習に使わず、原特徴と同じ人の基準音声から毎回計算した。

従来と同様、各回答の予測確率を出し、6回答を確信度加重平均して被験者ラベルを決めた。特徴を先に被験者平均して学習する方式ではない。音声のみと、文章難易度・専門語彙難易度を加えた統合版を比較した。統合版の2テキスト特徴は保存値で固定し、今回DB検索は行っていない。

## 結果
''' + tables + '''
## 結果から得られた考察

- 音声のみでは従来3特徴が旧20名70.0%、28名71.4%で、新候補の固定条件・内側選択を上回った。今回の候補への置き換えは精度向上につながらなかった。
- 従来3特徴から回答開始潜時だけを除いたcore2は旧20名55.0%、28名50.0%だった。この固定分類器・補正・集約方法では開始潜時が分類に寄与した可能性がある。ただし知識を直接測る特徴と証明したわけではない。
- core2からポーズを加えたcore3_pause、さらに音量標準偏差を加えたcore4は音声のみのAccuracyを改善しなかった。相関や説明可能性だけで追加することは有効とは限らず、情報の重複や小標本での係数推定の不安定さが原因候補。ただし原因を確定する実験は別途必要。
- 28名の統合版の内側選択は20/28名71.4%、Macro-F1=0.708、中Recall=55.6%で、従来3特徴の19/28名67.9%、Macro-F1=0.656、中Recall=44.4%より高かった。しかし差は正解1名分であり、旧20名では80%から50%へ低下した。安定して有効な改善と結論しない。
- 内側選択の音声のみは旧20名25.0%、28名42.9%と低かった。学習側で良い組合せが外側評価者へ移ると有効でない場合が多く、候補選択の不安定さを示す結果である。選択頻度や各分割の内側成績を保存し、低い結果も除外せず報告した。
- 次の仕様として新候補へ直ちに置き換える根拠は得られなかった。従来3特徴を比較基準に残し、短い無回答が高に寄る問題やテキスト特徴の再現性を先に点検する必要がある。

## 学習側での特徴選択頻度

''' + ft + '''

選択頻度はこの候補集合・分類器・選択基準内での頻度であり、理解度への因果的な重要度や最適性の証明ではない。

## 合計28名LOPOの旧・新別内訳

''' + st + '''

新8名の欄も、残りの新7名を含めて学習している。元20名だけで学習し新8名を全員未知として評価した前回の37.5%・50%とは異なる実験である。28名の数値が上がっても、独立ホールドアウトの性能が上がったとは言わない。

## 混同行列

''' + cmtext + '''
## 解釈上の制限

- 4候補を選ぶまでに20名・8名・28名の相関や誤分類を見ている。この候補選定段階のバイアスは内側LOPOでも消せない。候補内の組合せ選択は評価者を除外したが、全過程が独立な最終評価ではなく探索的再検証である。
- 同じLOPO結果から最も高い固定条件を選ぶ場合、その最高値は事後選択を含む。内側選択方式の性能と区別する。
- 統合版は専門語彙特徴の再計算不一致が未解決。旧・新で異なる特徴抽出挙動を含み得るため暫定値。
- 旧20名は低7名・中6名・高7名、28名は低12名・中9名・高7名。対象人数・分布が異なるため、20名と28名のAccuracy差だけを改善効果とはしない。
- 旧新のID重複がないことを確認したが、実際に別人物であることが必要。同一人物の別IDがあれば分割を修正する。
- 相関が高い特徴が分類にも有効とは限らない。今回の比較も候補の情報重複と録音条件依存を含む。
- 従来3特徴の旧20名LOPOは、保存済みの音声70%、統合80%と全員の予測ラベルが一致した。原音、得点、既存モデルの上書き・再学習は行っていない（本検証用モデルのみ分割ごとに学習）。

## 保存物

- metrics.csv：全条件の指標と混同行列
- participant_predictions.csv：全被験者の予測と確率
- answer_diagnostics.csv：回答単位の診断値
- feature_selections.csv / feature_selection_frequency.csv：選択結果と頻度
- inner_selection_scores.csv：各内側条件の評価値
- pooled_subgroup_metrics.csv：合計28名評価の群別内訳
- nested_vs_legacy_paired_tests.csv：内側選択対従来3特徴の改善・悪化と参考の対応あり正確検定（探索的・多重補正なし）
- metadata.json：入力ハッシュ、分割ごとの前処理統計量、選択ルール
'''
(OUT/'推奨音声特徴_LOPO再検証報告.md').write_text(report,encoding='utf-8')
print(m[['cohort','method','mode','accuracy','macro_f1','middle_recall']].to_string(index=False));print(st)
