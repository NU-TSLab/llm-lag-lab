from common import *
import argparse
def md(frame):
    d=frame.copy().fillna('未定義')
    return '| '+' | '.join(map(str,d.columns))+' |\n|'+ '|'.join(['---']*len(d.columns))+'|\n'+'\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in d.itertuples(index=False,name=None))
def metric_table(m,methods):
    rows=[]
    for method in methods:
        row={'方式':method}
        for scope,label in [('old20_LOPO','旧20名LOPO'),('all28_LOPO','28名LOPO'),('old20_to_new8','旧20名→追加8名')]:
            z=m[(m.scope==scope)&(m.method==method)]
            if len(z):
                z=z.iloc[0];row[label]=f'{int(z.correct)}/{int(z.n)}（{100*z.accuracy:.1f}%）'
        rows.append(row)
    return md(pd.DataFrame(rows))
def write(name,text):(OUT/name).write_text(text,encoding='utf-8')
def one():
    s=pd.read_csv(OUT/'step1/summary.csv');d=pd.read_csv(OUT/'step1/feasible_intervals.csv')
    bad=d[(d.scope=='old20_to_new8')&(d.calibration=='raw')&~d.mix_possible]
    write('01_確率融合の限界診断.md',f'''# 1．確率の混ぜ方だけで改善できるか

## 結論
旧20名で学習して追加8名を推定した場合、テキスト単独で間違った2名は、音声確率をどの割合で混ぜても正解にならなかった。現在の2モデルを使う限り、切替閾値や混合比率だけの改善ではこの2名を救えない。

## 方法
保存済みの、本人を学習から除外して得た低・中・高の予測確率を再利用した。各人の正解cについて、`(1-w)P_text[c]+w P_audio[c]`が他の2クラス以上になるw∈[0,1]の共通範囲を線形不等式で求めた。同点は実装のargmax順で確認し、10,001点の数値探索でも整合性を点検した。生確率と、過去に学習側だけで温度を選んだ校正後確率を別に分析した。

## 結果
{md(s)}

追加8名で不可能だった例：
{md(bad[['participant_id','truth','text_predicted','audio_predicted']])}

28名LOPOの生確率では、個人ごとに正解を知って割合を選べば24/28名が正解可能だった。しかし、追加8名ではテキスト6名正解に対して最大でも6名で、追加の救済余地はなかった。

## 解釈と限界
これは正解ラベルを使う**診断上の上限**で、実際に24名を正しく推定できる切替モデルを作った結果ではない。また、特徴を一つのLRへ入れる82.1%の方式や、音声情報自体の上限を示すものでもない。両モデルが中を最大にしなくても混合で中になる場合は理論上あるが、今回の2名は不等式を満たす区間が実際になかった。

出力：`step1/feasible_intervals.csv`、`summary.csv`、`validation.json`。
再実行：`./rakuten-env/bin/python 20261105/literature_methods_validation/step1_probability_feasibility.py`。
''')
def two():
    m=pd.read_csv(OUT/'step2/metrics.csv');c=pd.read_csv(OUT/'step2/inner_candidates.csv')
    freq=c[c.selected].groupby(['scope','mode','rep','C']).size().rename('選択回数').reset_index()
    write('02_基準音声別入力の比較.md',f'''# 2．基準音声を別の入力として使う比較

## 目的と方法
相対差の割り算や引き算によって有用な情報を失う可能性を調べるため、入力の表現だけを変更した。既存のVAD、質問中央値補正、中央値補完、RobustScaler、L2多クラスロジスティック回帰C=.1・balanced、6回答の確信度加重平均を維持した。

- `relative_all`：現在の3特徴すべての安定化相対差。
- `raw`：補正なしの回答3特徴。
- `relative_valid`：発声待ち時間は回答の生値、連続発話時間・内部発話割合のみ相対差。
- `difference_valid`：同2特徴のみ単純差。
- `separate_valid`：回答3特徴＋基準の連続発話時間・内部発話割合を別列に入力。
- `baseline_only`：基準の連続発話時間・内部発話割合だけ。`fusion_baseline_only`はテキスト＋この2値であり、回答音声を入力していない。

通常会話の冒頭待ち時間は口頭試問と誘発条件が対応していると確認できないため、主たる別入力から除いた。補足では基準の冒頭待ち時間も含む6列連結を試したが、これを妥当性の確認済み補正とは呼ばない。

固定条件の比較後、表現4方式（relative_all/raw/relative_valid/separate_valid）×C3値（.03/.1/.3）を、外す人を含まない学習側LOPOで選ぶ評価も行った。選択順はAccuracy→Macro-F1→列挙順。新8名の結果で選んでいない。

## 結果
{metric_table(m,['text','audio_relative_all','audio_raw','audio_separate_valid','fusion_relative_all','fusion_raw','fusion_relative_valid','fusion_separate_valid','fusion_baseline_only','nested_audio','nested_fusion'])}

学習側だけで選ばれた条件：
{md(freq)}

## 考察
別入力にすれば自動的に改善する、という仮説は今回支持されなかった。旧20名→追加8名では、統合の別入力は4/8で従来の相対差4/8と同数だった。28名LOPOでは15/28で、従来23/28を下回った。

相対差は非線形な比を含むが、別入力のLRは元の値の線形な和を主に使う。この表現力の違いと、特徴数増加に伴う推定不安定性が候補要因であり、基準音声が常に不要という意味ではない。基準のみ・テキスト＋基準の対照にも改善の一般性は見られなかった。

旧20名での音声のみの条件選択込み成績は18/20だったが、追加8名では3/8である。旧群での高精度を新規群の改善とは扱わない。28名は既に探索済みであり、この選択込み評価も過去の探索バイアスを消すものではない。

出力：`step2/metrics.csv`、`predictions.csv`、`inner_candidates.csv`、`paired_comparisons.csv`。固定OOF予測の参加者再標本化区間は、モデル再学習を含まない探索的な区間である。
再実行：`./rakuten-env/bin/python 20261105/literature_methods_validation/step2_baseline_covariates.py --nested`。補足：`step2_covariate_sensitivity.py`。
''')
def three():
    m=pd.read_csv(OUT/'step3/evaluation/metrics.csv');q=pd.read_csv(OUT/'step3/answer_position_features.csv')
    qc=q.groupby('cohort').agg(回答数=('participant_id','size'),自動QC通過=('automatic_qc_pass','sum'),時刻対応率中央値=('pause_classification_coverage','median'),ポーズ後話速測定件数=('post_within_pause_mora_rate_proxy','count')).reset_index()
    r=pd.read_csv(OUT/'step3/recording_rhythm_features.csv')
    methods=['text','fusion_relative_all','fusion_relative_all__rhythm','fusion_relative_all__position','fusion_relative_all__both','nested_audio','nested_fusion']
    corr=pd.read_csv(OUT/'step3/new_feature_score_correlations.csv');within=corr[corr.feature=='within_pause_rate_100chars']
    control=pd.read_csv(OUT/'step3/missingness_control_metrics.csv')
    write('03_ポーズ位置と発話リズムの検証.md',f'''# 3．異なる音声情報を少数追加する検証

## 実施内容
全168回答をQwen3-ForcedAligner-0.6BでローカルCPU処理し、既存転記と単語時刻を対応付けた。モデル版・重みrevisionを保存。GiNZAの`ginza.clauses`で節境界候補を取り出し、VADの内部ポーズを前後単語と対応付けた。これは人手検証済みの節境界ではない。

リズムは原著公開コードのBarkEnvelopeExtractorをcommit固定で再利用し、全196音声（回答168＋基準28）へ適用した。論文のCNNを学習したのではなく、包絡と包絡微分を4統計量へ低次元化した本研究向けの案である。

この段階の`audio`は文章難易度・専門語彙難易度を入力しない条件を指す。位置特徴は転記の構文・読み情報を使うため、完全な音響のみの方式とは区別する。リズム4特徴は音響から計算している。

## 追加特徴

|ブロック|特徴|定義・欠損|
|---|---|---|
|ポーズ位置|節内部ポーズ頻度|対応した節内ポーズ数/転記100文字。QC不通過は欠損|
|ポーズ位置|節境界ポーズ頻度|境界候補のポーズ数/節候補数。QC不通過は欠損|
|ポーズ位置|長い節内ポーズ後の話速近似|0.5秒以上の節内ポーズ後2秒の辞書モーラ数を単語時間で按分しVAD活動秒で除す。対象なしは欠損|
|リズム|包絡スペクトルのエントロピー|0.5～10Hz内のパワーの散らばり|
|リズム|2～8Hzの相対パワー|同帯域/0.5～10Hz。帯域は提案した固定値で最適値ではない|
|リズム|包絡微分のRMS|単位分散化した包絡の変化の強さ、1/秒|
|リズム|拍候補間隔の変動係数|包絡微分の正ピーク間隔の標準偏差/平均。3ピーク未満は欠損|

Qwen時刻は80ms格子。時刻を細かく出せたことと、実際の語の時刻が正しいことは異なる。文字列一致率は強制アラインメントの入力と出力の対応確認であり、聴取による時刻精度ではない。

リズムの分析範囲は既存VADでの最初～最後の活動。その内側の信号は二値化せず処理したが、範囲の端はVADに依存するため「完全にVAD非依存」とは呼ばない。音量の単位分散化は録音音量の単純な倍率を抑えるためで、雑音除去や理解度の正規化ではない。

## 測定の利用可能性
{md(qc)}

リズム抽出状態：{r.status.value_counts().to_dict()}。
自動QCは転記対応率95%以上、正時間の単語80%以上、ポーズ対応50%以上（ポーズなしを除く）。これらは自動処理の異常を検出する提案基準で、医学的/言語学的な妥当性を保証する閾値ではない。欠損の補完は学習側の中央値だけを使い、対象者を除外していない。

## 精度評価
従来の相対差方式と、段階2の別入力方式を固定基準として、追加なし/リズム4/位置3/両方7を比較。主要分類器は同じLR C=.1。さらに主基準（従来相対差）内でブロックとCを学習側LOPOだけで選んだ。分類ラベルは被験者のテスト得点由来であり、節ごとの理解度正解を作ったものではない。

{metric_table(m,methods)}

## 解釈上の注意
追加音響情報の予測的増分と、ポーズの思考原因の判定を区別する。自動候補が説明計画・知識不足を正しく識別したと断定しない。追加群に転記省略や対応困難が偏る場合、音声そのものの差と欠測の差を分ける必要がある。

被験者平均の節内ポーズ頻度とテスト点数のSpearman相関：
{md(within)}

相関は被験者単位で計算し、報告した21比較をまとめてBH補正した。関連する方向が見えても、分類へ追加して必ず改善するわけではない。欠損のある回答を平均するため、相関の有効人数も必ず併記する。

位置特徴の値を使わず、「測れなかったか」の3フラグだけを追加した負の対照：
{metric_table(control,control.method.unique().tolist())}

この対照は、追加特徴の効果を測定不能パターンだけで説明できないか調べるもの。位置や思考内容の正しさを保証しない。測定値の追加より欠測フラグの方が良い場合、位置情報の有効性を主張しない。群差の記述比較はMann–Whitney UとCliffのdeltaを保存し、点数範囲を追加8名にそろえた補足も行った。これも群差の因果的な除去ではない。

再実行は`step3_align.py`（専用環境）→`step3_rhythm.py`（既存環境）→`step3_pause_positions.py`（既存環境）→`step3_evaluate.py --nested`（既存環境）。各原音・転記は上書きしていない。処理名・閾値・単位・欠損規則は`step3/*protocol.json`に保存。
''')
def four():
    m=pd.read_csv(OUT/'step4/metrics.csv')
    write('04_TabICLv2比較.md',f'''# 4．同じ入力表で分類器だけを変える比較

## 方法
1人の6回答の特徴を先に平均し、1人を1行とした。同じ表の同じ被験者分割で、LR（C=.1、balanced）とTabICLv2（8アンサンブル、seed42、CPU、公開v2チェックポイント固定）を比較した。質問補正・欠損補完・尺度化は学習側だけで計算した。

テキスト2特徴、相対差音声3特徴、両者5特徴、別入力＋リズム＋位置の拡張入力を別々に比較した。拡張は段階3でテスト最高だったものを選んだのではなく、前もって両ブロックを含むものと決めた。

TabICLの内部正規化・アンサンブル・クラス事前情報の扱いまでLRと同一ではない。従って分類境界だけの差ではなく、固定した分類器一式の比較である。TabICLで今回の28名へ重みを微調整してはいない。旧20→追加8名は1名ずつ予測し、他の追加者を文脈に混ぜていない。

## 結果
{metric_table(m,m.method.unique().tolist())}

## 分かったこと
音声3特徴の同一入力では、TabICLで28名の正解人数が21→23名、中理解度Recallが2/9→6/9となった。一方で低クラスの正解は12→10名へ減り、追加8名の正解人数は4→5名だった。28名の対応比較は5名改善・3名悪化で、正確McNemar p≈.727。安定した優越性を確定したとは言えない。

統合ではTabICLの方が悪く、28名はLR22名対TabICL18名、追加8名は6名対4名だった。新しい分類器を使えば統合も良くなる、という仮説は支持されなかった。

LRの入力を回答別予測の加重平均から「特徴を先に6回答平均」に変える比較では、統合の追加8名成績は4→6名へ改善した。ただし、28名では23→22名へ低下した。さらに、従来のテキスト単独も追加8名で6名正解しており、既存テキストを上回ったわけではない。

補足で新しいTabICL音声確率を使って混合可能性を再計算すると、追加8名全員に正解可能な比率の区間があった。しかし、これは正解を知って個人ごとに割合を選ぶ診断である。旧20名のOOF結果だけで共通比率を選ぶと音声25%となり、実際の追加8名は5/8でテキスト単独6/8を下回った。この融合は全員低判定で、多数派基準と同じだった。全8名の正解可能区間に共通部分はなかった。新しい補完情報の候補は得たが、誰にどの割合で使うかを実用的に決められたわけではない。`step4/fusion_followup/`へ根拠を保存した。

## 比較の範囲
この段階は特徴を先に平均する方式で、従来の回答別確率の加重平均とは入力単位が違う。そのため、従来82.1%との数字だけからTabICLの優劣を決めない。対応する同じ表のLRと比較する。

欠損は6回答内の観測値だけで平均し、全6回答で測れない列は欠損のまま学習側中央値で補完した。対象者を除外していない。

新8名は過去から繰り返し分析しているため、改善した場合も独立した最終確認とは呼ばない。高理解度者が0名である点、全員低なら5/8という基準も併記する。Macro-F1は低・中・高の3クラス固定で算出しており、高のRecallは未定義。

出力：`step4/metrics.csv`、`predictions.csv`、`fold_audit.csv`、`paired_classifier_comparisons.csv`、`weights.json`、`validation.json`。
再実行：`20261105/literature_methods_validation/.venv/bin/python 20261105/literature_methods_validation/step4_tabicl.py`。
''')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--through',type=int,default=4);args=parser.parse_args()
    for f in [one,two,three,four][:args.through]:f()
    log('reports generated')
if __name__=='__main__':main()
