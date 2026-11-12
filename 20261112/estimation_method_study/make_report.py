"""Generate evidence-linked Japanese report exclusively from saved results."""
from research import *
from datetime import datetime,timezone


def table(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+
        ['|'+'|'.join(map(str,row))+'|' for row in rows])


def main():
    metrics=pd.read_csv(OUT/'comparisons/all_metrics.csv')
    def get(variant,scope='all28_LOPO'):
        return metrics[(metrics.variant==variant)&(metrics.scope==scope)].iloc[0]
    variants=[('従来テキストのみ','main:legacy_answer_lr:text:fixed'),
        ('従来音声のみ','main:legacy_answer_lr:audio:fixed'),
        ('従来テキスト＋音声','main:legacy_answer_lr:fusion:fixed'),
        ('6回答の特徴平均＋LR','main:lr_mean:fusion:nested'),
        ('集合RBFカーネル＋Ridge','main:bag_kernel:fusion:nested'),
        ('設問対応RBFカーネル＋Ridge','main:matched_kernel:fusion:nested'),
        ('加法スプライン＋LR','main:spline_gam:fusion:nested'),
        ('二次多項式＋LR','main:quadratic:fusion:nested'),
        ('RBF-SVM','main:svc_mean:fusion:nested'),
        ('得点Ridge回帰','main:ridge_score:fusion:nested'),
        ('得点GP回帰','main:gp_score:fusion:nested'),
        ('TabPFN-3.5-Fast分類','foundation:tabpfn35fast_class:fusion'),
        ('TabPFN-3.5通常版・native8','recipes:full_native8:fusion'),
        ('TabPFN-3.5-Fast得点回帰','foundation:tabpfn35fast_score:fusion'),
        ('TabICLv2得点回帰','foundation:tabiclv2_score:fusion'),
        ('従来統合＋WavLM差分PCA3','ssl:lr_mean:fusion_wavlm_diff3:nested'),
        ('OOF予測からの凸結合','stacking:OOF_Brier_L2_0.1'),
        ('過去の補正なし連続発話時間1特徴LR','controls:lr_person_weight1:raw_run')]
    mainrows=[]
    for name,v in variants:
        a=get(v);b=get(v,'old20_to_new8');c=get(v,'old20_LOPO')
        mainrows.append([name,f'{int(c.correct)}/20',f'{int(a.correct)}/28（{100*a.accuracy:.1f}%）',
            f'{a.macro_f1:.3f}',f'{int(b.correct)}/8（{100*b.accuracy:.1f}%）',f'{b.macro_f1:.3f}'])
    primary=table(['方式','旧20名LOPO','全28名LOPO','28名Macro-F1','旧20名→追加8名','8名Macro-F1'],mainrows)
    repeat=pd.read_csv(OUT/'comparisons/repeated_matched_summary.csv');rr=[]
    for scope in ['old20','all28']:
        for source,method,name in [('core','legacy_answer_lr','従来統合'),('core','lr_mean','特徴平均LR'),
            ('core','bag_kernel','集合カーネル'),('core','spline_gam','加法スプライン'),
            ('foundation','tabpfn35fast_class','TabPFN-Fast')]:
            z=repeat[(repeat.scope==scope)&(repeat.source==source)&(repeat.family=='fusion')&(repeat.method==method)].iloc[0]
            rr.append([scope,name,int(z.repeats),f'{100*z.accuracy_mean:.1f} ± {100*z.accuracy_sd:.1f}%',
                f'{100*z.delta_mean:+.1f}',f'{z.macro_f1_mean:.3f}',f'{100*z.mid_recall_mean:.1f}%',
                f'{int(z.better_splits)}/{int(z.equal_splits)}/{int(z.worse_splits)}'])
    repeated=table(['対象','方式','共通反復数','Accuracy平均±分割間SD','従来差（ポイント）','平均Macro-F1','平均中Recall','改善/同値/悪化した分割'],rr)
    rf=repeat[(repeat.scope=='all28')&(repeat.source=='foundation')&(repeat.family=='fusion')&(repeat.method=='tabpfn35fast_class')].iloc[0]
    rl=repeat[(repeat.scope=='all28')&(repeat.source=='core')&(repeat.family=='fusion')&(repeat.method=='legacy_answer_lr')].iloc[0]
    raf=repeat[(repeat.scope=='all28')&(repeat.source=='foundation')&(repeat.family=='audio')&(repeat.method=='tabpfn35fast_class')].iloc[0]
    ral=repeat[(repeat.scope=='all28')&(repeat.source=='core')&(repeat.family=='audio')&(repeat.method=='legacy_answer_lr')].iloc[0]
    q=pd.read_csv(OUT/'answer_target/metrics.csv');qr=[]
    for method,name in [('fixed_lr','固定LR'),('nested_lr','学習側調整込みLR'),('tabpfn35fast_class','TabPFN-Fast')]:
        for fam,fn in [('difficulty','設問ID＋文章・語彙難易度'),('semantic','設問ID＋意味4特徴'),('semantic_audio','同じ意味特徴＋音声3特徴')]:
            a=q[(q.scope=='all28_LOPO')&(q.method==method)&(q.family==fam)].iloc[0]
            b=q[(q.scope=='old20_to_new8')&(q.method==method)&(q.family==fam)].iloc[0]
            qr.append([name,fn,f'{int(a.correct)}/168',f'{int(b.correct)}/48',f'{b.macro_f1:.3f}'])
    qt=table(['分類器','入力','全168回答','追加48回答','追加Macro-F1'],qr)
    same=pd.read_csv(OUT/'comparisons/Q_identical_C_audio_effect.csv')
    same=same[same.class_weight=='balanced']
    st=table(['C（大きいほど正則化が弱い）','意味のみ','意味＋音声','音声追加差'],
        [[r.C,f'{int(r.text_correct)}/48',f'{int(r.fusion_correct)}/48',f'{int(r.difference):+d}'] for r in same.itertuples()])
    qa=pd.read_csv(OUT/'comparisons/Q_participant_paired.csv')
    qnew=qa[(qa.scope=='old20_to_new8')&(qa.method=='nested_lr')].iloc[0]
    paired=pd.read_csv(OUT/'comparisons/paired_vs_controls.csv')
    pp=paired[(paired.scope=='all28_LOPO')&(paired.reference=='main:legacy_answer_lr:fusion:fixed')&
              (paired.variant=='foundation:tabpfn35fast_class:fusion')].iloc[0]
    comparison=table(['比較','改善人数','悪化人数','Accuracy差','参加者ブートストラップ95%区間','対応のある正誤検定p'],[[
        'TabPFN-Fast 対 従来統合・28名',int(pp.improved),int(pp.harmed),f'{100*pp.accuracy_difference:+.1f}ポイント',
        f'{100*pp.bootstrap_low:+.1f}～{100*pp.bootstrap_high:+.1f}ポイント',f'{pp.mcnemar_p:.3f}']])
    # Verify protected originals before reporting preservation, rather than assume it.
    records=[]
    for manifest in ['protected_before.csv','semantic/readonly_sources.csv','ssl/readonly_model_sources.csv','controls/readonly_sources.csv']:
        for r in pd.read_csv(OUT/manifest).itertuples():
            actual=sha(r.path);assert actual==r.sha256,r.path
            records.append(dict(manifest=manifest,path=r.path,sha256=actual,unchanged=True))
    csv_new('verification/protected_after.csv',records)
    now=datetime.now(timezone.utc);started=datetime.fromisoformat(os.environ.get('STUDY_STARTED_UTC','2026-11-12T01:02:54+00:00'))
    elapsed=(now-started).total_seconds()/60
    corev=json.loads((OUT/'repeated/validation.json').read_text());fv=json.loads((OUT/'foundation_repeated/validation.json').read_text())
    result=f'''# 理解度推定方法の文献調査・実測比較報告

作業開始：{started.isoformat()}。本報告生成：{now.isoformat()}。生成時点の経過：約{elapsed:.1f}分。

## 1．結論

従来方式より良い推定方法がないかを確かめるため、2026年のTabPFN-3.5・TabICLv2、集合カーネル、低自由度の非線形モデル、得点回帰、意味特徴、WavLM音声埋め込み、予測の組合せを実装・実行した。**今回比較した新方式は、従来統合の全28名23/28名を安定して上回らず、旧20名から追加8名への推定でも、過去の補正なし1特徴LRの7/8名を上回らなかった。**

最新モデルを導入すれば解決する、あるいは音声特徴を増やせば改善する、という結果ではなかった。一方、回答内容を直接表す意味特徴は、回答単位の暫定採点との一致を改善した。ただし、その補助評価でも「音声を足した効果」と「正則化の違い」を区別すると、音声の優位性は確定できなかった。

## 2．何を正解として、どのように評価したか

- 主評価P：正式ペーパーテスト得点から作成した被験者の低・中・高。境界は36・56点のまま変更していない。28名・各6回答、合計168回答を使用した。読解後の得点であり、読解前の事前知識を直接測ったものではない。
- 旧20名LOPO：1名の6回答を全て除き、残り19名で学習して1名を予測する操作を20回行った。
- 全28名LOPO：同様に27名で学習し、除外した1名を予測する操作を28回行った。追加群の人を評価する際、他の追加群7名が学習側に入る。
- 旧20名→追加8名：20名だけで学習し、8名は1人ずつ推論した。他の評価者の特徴やラベルで標準化・PCA・モデルを更新していない。
- 追加8名は低5名・中3名・高0名。全員低と出すだけでも5/8名である。既に繰り返し分析しているため、未使用の独立最終テストとは呼ばない。
- 補助評価Q：過去にAIが回答内容を低・中・高に暫定採点した168回答。Pとは別の目標であり、人間による独立した採点確認は未完了。Qのラベルや採点理由をPの入力にしていない。

被験者を分離し、欠損値の中央値補完、RobustScalerによる尺度変換、質問別中央値補正、PCA、モデル設定の選択は、その都度学習側だけで求めた。調整込み方式では、学習側の被験者をさらに1名ずつ除くLOPOで設定を決めた。分類はMacro-F1、Balanced Accuracy、Accuracyの順、得点回帰はMAE、RMSEの順に選んだ。モデル種類自体を選ぶ検証も別途実施した。

ただし、元の音声3特徴やVAD設定は過去に28名の結果を見て選ばれている。今回の内側評価によって、その過去の選択バイアスが消えるわけではない。

## 3．従来法の再現と比較結果

{primary}

主な表では、音声3特徴を用いる方式はテキスト2特徴との統合条件を掲載した。音声なし・音声のみ、固定設定、追加入力、モデル選択などの全結果は `comparisons/all_metrics.csv` にある。同ファイルの173種類は入力・設定・段階の組合せ数であり、173個の独立した研究手法という意味ではない。Macro-F1は低・中・高の3クラスを固定して平均し、正解例のない高もF1=0として計算した。追加8名のMacro-F1が低く見える一因であり、28名の値と直接比較しない。

過去の「補正なし連続発話時間1特徴LR」は、6回答の平均値を1人の入力として、C=0.1・class_weight=balanced・sample_weight=1で学習する。今回の特徴平均LRは各人の損失に重み6を置き、回答単位学習との損失規模を合わせた。同じCでも正則化と損失の比が変わるため、両者の差を入力の平均化だけの効果と解釈しない。1特徴法は追加8名7/8名だが、全28名では18/28名である。一方だけの評価で最良とは決められない。

![方法比較](figures/図1_推定方法別_正解人数.png)
![混同行列](figures/図2_混同行列_主方式比較.png)

## 4．何のために、何を変更したか

|明らかにしたいこと|実際の処理名と変更|採用理由・限界|
|---|---|---|
|回答単位予測の集約が不利なのか|6回答の補正後特徴を算術平均し、被験者単位の多クラスロジスティック回帰へ入力|学習単位を被験者ラベルPと合わせる。回答ごとのばらつきは失われる|
|平均で捨てる回答差が有効か|6×6の回答対のRBF類似度を平均した集合カーネル＋Ridge、同じ設問だけの6対を平均する対照|分布の違いを表す。6問は同一分布からの無作為標本ではなく、分布回帰の理論保証をそのまま移せない|
|直線的な判断が原因か|二次スプライン変換＋正則化LR、二次多項式＋LR、RBF-SVM|少数データで非線形性を限定して検証。スプラインはNAMの完全再現ではない|
|3分類に丸める前の得点情報が役立つか|Ridge回帰、RBF Gaussian Process回帰、TabPFN・TabICL回帰で得点を予測し、元の36・56点で分類|得点差を直接学ぶ。MAEが小さくても境界をまたげば誤分類になる|
|少数データ用の新しい事前学習が役立つか|TabPFN-3.5-Fast、通常版の公開重みをCPUでローカル推論。TabICLv2の得点回帰も比較|19～27人でも利用可能。別タスクで学習した事前分布は本課題に適合するとは限らない|
|文章の難しさではなく内容との関連が必要か|固定した9月の参考回答への多言語E5 cosine類似度、重要概念の被覆率、無回答表現、log文字数|新たな採点ラベルを入力せず意味的関連を測る。誤概念を含んでも類似度は高くなり得る|
|時間的3特徴以外の音声情報が必要か|WavLM-base-plusを固定して196録音を再特徴化、回答埋め込みと基準音声との差、学習側PCA3・5成分|声質や音響情報を広く含める。ただし最終層平均は局所的な言いよどみをぼかし、話者・録音条件も混在する|
|単独方式より組合せが安定するか|学習側OOF予測に対するBrier損失で、非負・和1・等重みへのL2罰則0.1の凸結合を学習|評価者本人を重み学習にも含めない。均等平均も対照。原著Super Learner全体の再現ではない|

有限候補：LRのC=0.03・0.1・0.3・1、スプライン3ノット・次数2、RBFの係数0.1・0.5・2を特徴次元数で割った値、集合Ridgeのalpha=0.01・0.1・1・10、得点Ridgeのalpha=0.1・1・10・100、GPの事前標準偏差20点・観測雑音4/8点。SVMはC=0.1・1・10と係数0.5・2。モデル別の正確な順序・同点処理は `candidate_protocol.json` と `methods.py` に記録した。

TabPFNは基本4アンサンブル・seed42。入力の共有尺度変換を外すnative条件、8アンサンブル、balanced出力、通常版でも比較した。Fast native8は全28名22/28名、追加8名5/8名。通常版native8は19/28名・5/8名であり、Fast版を選んだことだけが不振の原因とはいえない。外部API・追加の微調整・Plus/Thinkingは使用していない。

## 5．新方法が良くならなかった理由として、どこまで確認できたか

### 5.1 最新分類器は、別の人を正解にする一方で別の人を間違えた

TabPFN-Fastの全28名の混同行列は、行を正解、列を予測の低・中・高とすると `[[8,4,0],[3,6,0],[0,0,7]]` だった。中は6/9名、高は7/7名を識別したが、低12名中4名を中にした。クラスごとの改善と悪化が相殺され、全体では従来の23名に対して21名になった。

{comparison}

この区間は同じ人の保存済み予測を参加者単位で1万回再抽出したもので、全ての学習と過去の探索を再実行した最終性能保証ではない。複数比較のBH補正値もCSVへ保存した。

追加8名では、同じTabPFNのテキストだけ5/8名から統合5/8名となり、2名改善と2名悪化が相殺された。P012は低→高に悪化し、P022は中→低に悪化した。統合モデル内で音声ブロックだけを学習側中央値へ置く比較では、正解クラス確率への音声寄与はそれぞれ約−0.239、−0.159だった。ここまでは、モデルが音声値をどちらに使ったかという計算上の根拠である。

また、調整込み集合カーネルの追加8名5/8名は、8名全員を低と予測した結果である。正解人数が従来統合4名より多いことだけを改善と呼ばず、中の識別が0/3名だった点も確認した。

ただしP025は、別学習のテキストモデルで高→統合で中へ改善したものの、統合モデル内の音声を中央値にしても中だった。この人の中確率への音声寄与は約−0.056であり、「音声の値が直接救った」とは言えない。特徴を追加して再学習するとテキスト側の判断式も変わるため、別々のモデルの正誤差と、その人の音声値の直接寄与は異なる。

寄与はテキスト・音声の2ブロックを全組合せで中央値へ置く正確な2群Shapley計算で求めた。中央値への置換は現実にはない特徴の組合せを作る可能性があり、因果効果・知識検索の証拠ではない。個別値は `diagnostics/modality_decomposition.csv` に匿名IDで記録した。

### 5.2 得点を直接予測しても、分類境界の問題は残った

TabPFN回帰の追加8名では、例えば正式32点の人を約39.4点と予測して低→中へ誤分類した。一方、52点を約38.0点と予測した人は14点程度の誤差があっても中クラスには一致した。したがって、得点MAEと3分類Accuracyは同じ改善基準ではない。

平均値だけの判定が原因か確認するため、元の36・56点は変えず、TabPFNの予測CDF、TabICLの分位点、GPの正規予測分布から低・中・高の区間確率を計算する追加比較も行った。TabPFNは全28名15→17名と改善したが、追加8名は4名のまま。予測分布の使い方だけでは解消しなかった。TabICLは100分位点の近似を用いたため、厳密なCDFと同一とはしていない。

![得点回帰](figures/図3_得点回帰と分類境界.png)
![追加8名の個別比較](figures/図4_追加8名_個別予測.png)

### 5.3 意味特徴・WavLMも、情報を増やしただけでは改善しなかった

Pの推定では、難易度2特徴に意味4特徴を加えた調整込みLRは全28名12/28名、音声も加えると20/28名で、従来統合23/28名に届かなかった。WavLM差分PCA3を従来統合へ追加したLRは20/28名・追加8名6/8名だった。6/8名は従来統合4/8名より良いが、従来テキスト6/8名と同じで、過去の1特徴法7/8名を超えていない。

WavLMの回答表現と基準音声のcosine類似度は、他人の基準より自分の基準が高い人が21/28名だった。話者・録音条件・基準内容が混在することと整合するが、話者性が誤分類の原因だと証明したわけではない。PCAは分散を残す処理であり、理解に関連する情報を必ず残す処理ではない。

原音の切断やVADの再探索は今回は行わず、WavLMは沈黙を含め8秒チャンクの有効フレーム平均を使った。単語ごとの発音精度や局所的なイントネーションを測定した実験ではない。

## 6．条件やモデル自体を選べば解決するか

モデル別の調整に加え、学習側のLOPOで従来LR・特徴平均LR・TabPFN分類・TabPFN得点・TabICL得点からモデル自体を選んだ。融合モデルだけから選んでも、テキスト／融合の両方から選んでも、全28名では23/28名、旧20名→追加8名では4/8名だった。選択側の人数が少なく、旧群で有利な設定が追加群にそのまま有利とは限らない。

さらに、旧20名と全28名について層化4分割を繰り返し、学習者側の条件選択も毎回やり直した。通常手法は{corev['repeats']}反復、基盤モデルは{fv['repeats']}反復を実行し、下表は同じ乱数seedで比較できる共通分割だけを使用した。

{repeated}

同じ人を繰り返し使った感度分析であり、新しい被験者での再現試験でも、反復回数分の独立標本でもない。LOPOより学習人数が少ないため、絶対精度をそのままLOPOと比較しない。

全28名の共通{int(rf.repeats)}分割では、TabPFN-Fast統合の平均Macro-F1は約{rf.macro_f1_mean:.3f}で従来統合の約{rl.macro_f1_mean:.3f}を上回り、中Recallも約{100*rf.mid_recall_mean:.1f}%対{100*rl.mid_recall_mean:.1f}%だった。一方、Accuracyは約{100*rf.accuracy_mean:.1f}%対{100*rl.accuracy_mean:.1f}%と低かった。Macro-F1が上回ったのは{int(rf.repeats)}分割中{int(rf.macro_f1_better_splits)}分割であり、全ての指標が悪いわけではないが、一貫した優位でもなかった。評価基準をAccuracyから変更して最高候補を後付けするのではなく、クラス間のトレードオフとして報告する。音声のみでも反復平均AccuracyはTabPFN約{100*raf.accuracy_mean:.1f}%対従来約{100*ral.accuracy_mean:.1f}%だったが、入力単位も異なり、全28名LOPOでは20/28名対22/28名で逆転した。

![反復比較](figures/図5_反復分割_従来統合との差.png)

## 7．補助評価：回答内容に合わせた推定を行うとどうなったか

Pの被験者得点と、各回答が正しく説明できたかは異なる。そのため別実験として、過去のAI内容ラベルQを目標にした。同じ人の6回答は必ずまとめて学習側から外し、設問IDのone-hotを全方式に付けた。意味4特徴は参考回答とのE5類似度・重要概念被覆率・無回答表現・log文字数である。

{qt}

学習側だけで調整したLRでは、追加48回答で意味のみ36件に対して音声追加38件だった。しかし、前者はC=0.03、後者はC=1を選んでいた。Cをそろえた比較は以下の通りである。

{st}

**C=1では、意味のみ39件に対し音声追加38件である。したがって36→38件だけを根拠に、音声が理解度を補えたとは結論しない。** C=1の意味のみ39件も、追加8名の結果を見た比較値であり、新しい最終設定として独立評価されたものではない。

調整込み方式の36→38件では改善{int(qnew.rescued_answers)}回答、悪化{int(qnew.harmed_answers)}回答。6回答を同じ被験者のまとまりとして再抽出したAccuracy差の95%区間は{100*qnew.participant_bootstrap_low:+.1f}～{100*qnew.participant_bootstrap_high:+.1f}ポイントだった。ラベル自体のAI採点誤差はこの区間で評価していない。

全168回答でも固定Cでは意味122件→音声追加118件へ低下する一方、調整込みでは118件→122件となった。比較時の設定・目標・単位をそろえずに「音声の効果」と解釈すると誤ることを確認した。

Qの個別例も、統合モデル内で音声を学習中央値に置いた対照で確認した。P002・q4は正解ラベル高、意味モデル中、統合高で、統合内の音声を中央値にすると中へ戻った。高対中のlogit差への音声寄与は約+0.628で、連続発話時間+0.348、内部発話割合+0.272、待ち時間+0.008だった。この回答では、その人の音声値がモデル内の高判定を押したことまでは確認できる。

逆にP008・q3は意味モデル高→統合中で正解したが、音声を中央値にしても中だった。中対高への音声寄与は約−0.649で、主に内部発話割合−0.825が中判定を弱めていた。したがってこの正解化は、音声値が中判定を押した例ではない。これらは暫定Qに対する計算上の説明であり、流暢さが実際の理解を示したと証明したものではない。詳細は `answer_target/new8_audio_contributions.csv`。

![回答Q](figures/図6_回答内容Q_補助比較.png)

## 8．現在確認できたこと／まだ言えないこと

確認できたことは、有限の候補と今回のデータにおいて、①新しい分類器だけでは従来統合の優位を更新しなかった、②得点回帰は分類境界の誤りを解消しなかった、③意味特徴や音声埋め込みの追加にも汎用的な改善はなかった、④別モデルの正誤差は音声値の直接寄与と一致しない例がある、⑤回答単位の改善候補も正則化をそろえると音声優位と断定できない、という点である。

まだ言えないのは、「音声に理解の情報がない」「追加8名が悪いデータ」「従来法が理論上最適」「新規被験者でも82.1%」「音声が知識検索困難を測った」という主張である。標本が28名しかなく、追加群に高クラスもない。既存の発声待ち時間は質問終了からではなく、最初の5秒を切った録音の開始から検出された活動までである。息・笑い・雑音と説明・フィラーの分離も自動的に保証されない。旧群と追加群では手動転記・ASRなど文字起こし工程の差もあり、今回は逐語性を全件監査したものではない。

## 9．次に何を行うべきか

1. 被験者全体の得点Pを推定したいのか、個々の説明の正しさQを推定したいのかを主目的として固定する。両方を同じ正解として扱わない。
2. Qを主目的にする場合は、今回の意味特徴の比較を土台に、人間が匿名・ラベル非提示で採点した回答ラベルを用意する。新規AI採点をそのまま正式正解にしない。
3. Pを主目的にする場合は、従来統合と強いテキスト／補正なし1特徴対照を残す。音声の追加条件は学習側だけで選び、改善人数だけでなく悪化人数と中クラス識別を確認する。
4. 局所韻律を追加する前に、逐語文字起こし、実発声と呼吸の区分、用語の時刻、発声依頼時刻を測定監査する。WavLM平均の不振だけで局所韻律の価値は否定できない。
5. 特徴・前処理・分類器・集約を固定し、結果を一度も見ていない被験者で、テキストに音声を加える利益が損失を上回るか最終検証する。今回の追加8名を新しい独立テストに再利用しない。

## 10．再現性・ファイル保全・文献

元ファイル{pd.read_csv(OUT/'protected_before.csv').shape[0]}件に加え、今回参照した既存モデル・参考回答・対照コードをSHA-256で照合した。変更なしの照合結果は `verification/protected_after.csv`。人名は報告・新しい比較表で匿名IDとした。元の音声・テキスト・正解ラベル・過去の結果・仮想環境は編集していない。

個人データはローカルCPUのみで推論した。公的モデル重みとパッケージのダウンロード以外に外部API・DB・有料推論は利用していない。基盤モデル実行時にはネットワーク接続を遮断した。新しい依存は本フォルダ内vendorへ配置し、既存環境は更新していない。

根拠と適用判断は [文献調査と採否](文献調査と採否.md)、実行手順は [再実行方法](再実行方法.md)。主要文献は [TabPFN-3.5（2026）](https://arxiv.org/abs/2609.17895)、[TabICLv2（2026）](https://arxiv.org/abs/2602.11139)、[会話音声の自動採点研究（2026）](https://aclanthology.org/2026.aimecon-main.11/)、[Distribution Regression（2016）](https://www.jmlr.org/papers/v17/14-510.html)、[WavLM（2022）](https://arxiv.org/abs/2110.13900)、[モデル選択バイアス（2010）](https://www.jmlr.org/papers/v11/cawley10a.html)。英語能力や不確実性の結果を専門知識理解へ直接外挿していない。

入力・補正・集約式の詳細は [処理仕様](処理仕様_入力と学習.md)、選ばれた設定と誤分類の集中は [補足点検](設定選択と誤分類の安定性_補足.md) に整理した。

主な成果物：`comparisons/all_metrics.csv`（全被験者方式比較）、`comparisons/all_predictions.csv`（匿名個別予測）、`comparisons/paired_vs_controls.csv`、`comparisons/repeated_matched_summary.csv`、`answer_target/`（Q補助評価）、`figures/`（6図のPNG/PDF/SVG）、新規分析スクリプト。既存システムの本番モデルは置換していない。
'''
    md_new('推定方法検討_総合報告.md',result)
    md_new('研究進捗報告用_要約.md',f'''# 研究進捗報告用の要約

## 明らかにしたいこと
音声追加の効果が新しい推定方式でも維持されるか、また分類器・入力表現・目標のどこを変えると改善するかを調べた。

## 実施内容
被験者単位のLOPOと旧20名から追加8名への推定で、正則化LR、集合カーネルRidge、加法スプライン、得点回帰、2026年のTabPFN-3.5・TabICLv2、E5意味特徴、WavLM音声埋め込みを比較した。欠損補完・標準化・質問補正・PCA・条件選択には学習者だけを使用した。反復4分割とモデル種類自体の選択も行った。

## 得られた結果
従来統合は28名中23名、TabPFN-Fastは21名、集合カーネルは22名を正解とした。追加8名では従来テキスト6名、従来統合4名、TabPFN-Fast5名、過去の補正なし連続発話時間1特徴LR7名であり、新方式が安定して上回る結果は得られなかった。

回答内容の暫定AIラベルでは、意味特徴のみ36/48回答から音声追加38/48回答になったが、正則化Cをそろえると意味のみ39/48回答、音声追加38/48回答だった。したがって、36→38回答だけを音声の改善効果とは言えない。

## 考察と今後
今回確認できたのは、モデルを新しくしたり入力を増やしたりするだけでは改善しないことと、改善の説明には比較条件をそろえる必要があることだった。今後は、被験者の総合理解度と回答内容の正しさを区別し、回答採点と発話測定を確認してから方式を固定する。その後、未使用の新規被験者でテキスト単独に対する音声の追加効果を検証する。

図表：総合比較は図1、誤分類の内訳は図2、設定の不安定さは図5、Pと異なる回答内容Qの結果は図6を使用する。Qは未確認のAIラベルであると必ず説明する。
''')
    json_new('verification/report_generation.json',dict(started_utc=started.isoformat(),report_utc=now.isoformat(),
        elapsed_minutes=elapsed,protected_checks=len(records),primary_target='P',auxiliary_target='Q',
        report_numeric_tables_from_saved_csv=True))
    print('Report created; originals verified:',len(records),flush=True)


if __name__=='__main__':main()
