from run import *
os.environ['MPLCONFIGDIR']=str(HERE/'runtime_cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})


def savefig(fig,name,note):
    fig.text(.5,.012,note,ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.085,1,.94),h_pad=3,w_pad=2)
    for ext in ['png','pdf','svg']:fig.savefig(new_path(f'figures/{name}.{ext}'),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def main():
    summary=pd.read_csv(HERE/'summary.csv');trial=pd.read_csv(HERE/'trial_metrics.csv');person=pd.read_csv(HERE/'participant_stability.csv')
    classes=pd.read_csv(HERE/'class_cohort_results.csv');composition=pd.read_csv(HERE/'composition_sensitivity.csv');pair=pd.read_csv(HERE/'rescue_harm_by_person.csv')
    timing=json.loads((HERE/'timing.json').read_text());validation=json.loads((HERE/'validation.json').read_text())
    parts=pd.read_csv(HERE/'diagnostic_audio_shapley.csv');cases=pd.read_csv(HERE/'diagnostic_cases.csv');boundary=pd.read_csv(HERE/'boundary_diagnostics.csv')
    names=dict(text='テキストのみ',audio='音声のみ',fusion='テキスト＋音声');colors=['#81949e','#64a7b9','#216684']
    fig,ax=plt.subplots(figsize=(11,5.2))
    for i,family in enumerate(FAMILIES):
        z=trial[trial.family==family];count=z.correct.value_counts().reindex(range(7),fill_value=0);r=summary[summary.family==family].iloc[0]
        ax.bar(np.arange(7)+(i-1)*.24,100*count/len(z),width=.23,color=colors[i],label=names[family]+f'（平均{100*r.mean_accuracy:.1f}%）')
    ax.set_xticks(range(7),[f'{i}/6名\n{i/6*100:.1f}%' for i in range(7)]);ax.set_ylabel('全試行に占める割合（%）');ax.set_xlabel('評価6名の正解人数と正解率');ax.legend(fontsize=10);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle(f'図1　無作為22名学習・6名評価：{validation["trials"]:,}通りの精度分布',fontsize=15)
    savefig(fig,'図1_精度分布','重複分割なし・被験者分離・固定LR C=0.1。最初の1回はテキスト5/6、音声・統合6/6。\n同じ28名の繰返し診断であり、試行は独立な新規被験者ではない。')
    order=person[person.family=='fusion'].sort_values(['error_rate','participant_id'],ascending=[False,True]).participant_id.tolist()
    heat=person.pivot(index='participant_id',columns='family',values='error_rate').reindex(index=order,columns=FAMILIES)
    meta=person[person.family=='fusion'].set_index('participant_id');fig,ax=plt.subplots(figsize=(7.5,12.8))
    ax.imshow(100*heat.to_numpy(),cmap='Reds',vmin=0,vmax=100,aspect='auto')
    for i,pid in enumerate(order):
        for j in range(3):
            value=100*heat.iloc[i,j];ax.text(j,i,f'{value:.1f}%',ha='center',va='center',fontsize=10,color='white' if value>60 else 'black')
    ax.set_xticks(range(3),[names[f] for f in FAMILIES],fontsize=10)
    ax.set_yticks(range(28),[f'{pid}（{meta.loc[pid,"truth"]}・{int(meta.loc[pid,"official_score"])}点・'+('追加' if meta.loc[pid,'cohort']=='new8' else '旧群')+'）' for pid in order],fontsize=9)
    fig.suptitle('図2　誰が、学習メンバーを替えても誤分類されるか',fontsize=14)
    savefig(fig,'図2_被験者別誤分類率','各人が評価側に入った試行のみを分母とする。数値は誤分類率（低いほど良い）。\n学習22名の違いに対する感度であり、本人の理解が変化した実験ではない。')
    fig,axes=plt.subplots(1,3,figsize=(12.6,5.1))
    for ax,r in zip(axes,summary.itertuples()):
        cm=np.array(json.loads(r.pooled_cm));pct=100*cm/cm.sum(1,keepdims=True);ax.imshow(pct,cmap='Blues',vmin=0,vmax=100)
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{pct[i,j]:.1f}%\n({cm[i,j]:,})',ha='center',va='center',fontsize=10,color='white' if pct[i,j]>55 else 'black')
        ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS);ax.set_xlabel('予測');ax.set_ylabel('正解');ax.set_title(names[r.family])
    fig.suptitle('図3　全試行の誤分類方向（行内割合・括弧内は延べ評価回数）',fontsize=14)
    savefig(fig,'図3_延べ混同行列','同じ28名の重複評価。括弧内の件数を独立した人数として扱わない。\n正解はペーパーテスト得点由来の低・中・高。')
    fig,axes=plt.subplots(1,2,figsize=(11.8,5.3))
    for ax,cov,title in zip(axes,['test_mid','test_new'],['評価6名のうち中理解度の人数','評価6名のうち追加群の人数']):
        for family,color in zip(FAMILIES,colors):
            z=composition[(composition.family==family)&(composition.composition_variable==cov)]
            ax.plot(z.value,100*z.mean_accuracy,'o-',label=names[family],color=color)
        ax.set_xlabel(title);ax.set_ylabel('平均Accuracy（%）');ax.set_ylim(0,105);ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('図4　評価する人の構成によって、見かけの精度も変わる',fontsize=14)
    savefig(fig,'図4_評価群構成と精度','各人数条件に該当する試行の平均。学習側の構成も同時に変わる。\n構成差の記述であり、中理解度や追加群であることの因果効果ではない。')
    # Conditional descriptive paired difference, uncertainty resampled at the person level.
    rng=np.random.default_rng(2026111251);diffrows=[]
    for family in ['audio','fusion']:
        a0=person[person.family=='text'].set_index('participant_id').error_rate.sort_index()
        b0=person[person.family==family].set_index('participant_id').error_rate.sort_index();delta=(a0-b0).to_numpy()
        draws=delta[rng.integers(0,28,size=(20000,28))].mean(1);ci=np.percentile(draws,[2.5,97.5])
        diffrows.append(dict(family=family,mean_person_accuracy_difference=delta.mean(),conditional_person_bootstrap_low=ci[0],conditional_person_bootstrap_high=ci[1],
            caution='Resamples saved person-level rates; does not refit models, redo feature search or account for overlapping learning samples. Exploratory only.'))
    csv_new('conditional_person_bootstrap.csv',diffrows)
    summarylines=[]
    for r in summary.itertuples():summarylines.append(f'|{names[r.family]}|{100*r.mean_accuracy:.1f}%|{100*r.median_accuracy:.1f}%|{100*r.p025_accuracy:.1f}～{100*r.p975_accuracy:.1f}%|{r.perfect_trials:,}回（{100*r.perfect_trials/r.trials:.1f}%）|{r.pooled_macro_f1:.3f}|')
    worst=person[person.family=='fusion'].sort_values(['error_rate','participant_id'],ascending=[False,True]).head(8)
    personlines=[]
    for r in worst.itertuples():personlines.append(f'|{r.participant_id}|{r.truth}・{int(r.official_score)}点|{r.evaluations:,}|{100*r.error_rate:.1f}%|低{100*r.predicted_low_rate:.1f}%／中{100*r.predicted_mid_rate:.1f}%／高{100*r.predicted_high_rate:.1f}%|')
    classlines=[]
    for family in FAMILIES:
        r=summary[summary.family==family].iloc[0];cm=np.array(json.loads(r.pooled_cm));rec=cm.diagonal()/cm.sum(1)
        classlines.append(f'|{names[family]}|{100*rec[0]:.1f}%|{100*rec[1]:.1f}%|{100*rec[2]:.1f}%|')
    pairlines=[]
    for comparison in pair.comparison.unique():
        b=pair[pair.comparison==comparison];pairlines.append(f'|{comparison}|{int(b.rescued.sum()):,}|{int(b.harmed.sum()):,}|{int(b.both_wrong.sum()):,}|')
    caselines=[]
    for r in cases.itertuples():
        v=parts[parts.participant_id==r.participant_id];harm=v.sort_values('contribution_to_true_minus_competing_probability').iloc[0];helpful=v.sort_values('contribution_to_true_minus_competing_probability',ascending=False).iloc[0]
        dominant=harm if r.fusion_prediction!=r.truth else helpful
        caselines.append(f'|{r.participant_id}|{r.trial}|{r.truth}|{r.text_prediction}→{r.fusion_prediction}|{r.neutral_audio_prediction}|{dominant.feature}：{dominant.contribution_to_true_minus_competing_probability:+.3f}|')
    text=f'''# 無作為22名学習・6名評価の反復検証と誤分類要因

## まず概要

### 何を明らかにしたかったか

最初の無作為分割で音声・統合が6/6名正解だった結果が、分割を変えても維持されるかを調べた。また、分類できない人が特定の人に集中するのか、学習する22名の組合せで変わるのか、音声がテキストの誤りを直す／壊す状態を調べた。

### 手法と実施内容

28名から22名学習・6名評価を、重複しない無作為分割で{validation['trials']:,}通り実行した。可能な全分割は376,740通りであり、今回はその有限な一部を事前の固定回数で抽出した。結果を見て良い分割を選んだり、悪い結果を除外したりしていない。1回目は前回の単一分割と予測確率まで一致した。

同じ人の6回答は必ず同じ側へ入れた。テキスト2特徴・音声3特徴・統合5特徴それぞれのL2多クラスロジスティック回帰C=0.1を比較し、合計{validation['n_fits']:,}モデルを学習した。基準相対差・質問別中央値・欠損補完・RobustScalerの統計量は各回の学習22名だけから求めた。6回答の確率は上位2確率差（最低0.05）で加重平均した。分類器・特徴・VAD・ラベルを追加探索した実験ではない。

### 主結果

|方法|平均Accuracy|中央値|試行間の中央95%範囲|6/6名正解の試行|延べ予測のMacro-F1|
|---|---:|---:|---:|---:|---:|
'''+ '\n'.join(summarylines)+f'''

試行間の中央95%範囲は分割結果の分布であり、未知母集団への精度の95%信頼区間ではない。延べMacro-F1と各試行のMacro-F1平均も計算が違う。各試行に正解例のないクラスも固定3クラスのF1=0で扱ったため、Accuracyだけでなくクラス別のRecallも示す。

### 結果から言えること

最初の6/6名正解は、この28名に対する一つの分割の結果である。全員を安定して分類できたことや、未知の参加者でも100%になることは意味しない。評価6名の顔ぶれに加え、学習22名の違いでも判定は変わる。以下では、誤分類の集中、クラスごとの難しさ、モデル内部での音声の寄与を分けて記す。

## 1．どの理解度が分類しにくいか

|方法|低Recall|中Recall|高Recall|
|---|---:|---:|---:|
'''+ '\n'.join(classlines)+'''

このRecallは全試行を合計した延べ評価に対する値である。同じ人を何度も評価しているので、評価件数を独立した新規人数として検定しない。元の正解人数は28名（低12・中9・高7）のままである。

## 2．特に分類しにくかった人

|被験者|正解|評価された回数|統合の誤分類率|予測されたクラスの割合|
|---|---|---:|---:|---|
'''+ '\n'.join(personlines)+'''

誤分類率が高い人は、単一の不運な分割だけでなく、多くの学習集団で同様の誤りが残る。逆に低・中・高への予測が混在する人は、学習メンバーへの依存がある。どちらも本人の知識が試行ごとに変化した意味ではない。

境界までの距離と誤分類率のSpearman相関は`boundary_diagnostics.csv`に記録した。得点境界から離れた人も誤るなら、境界の曖昧さだけでは説明できない。この相関の独立人数は28名であり、試行数ではない。

## 3．音声による改善と悪化

|比較|テキスト誤り→正解（延べ）|テキスト正解→誤り（延べ）|両方誤り（延べ）|
|---|---:|---:|---:|
'''+ '\n'.join(pairlines)+'''

同じ人でも分割により状態が変わり得るため、人数ではなく延べ回数とした。`rescue_harm_by_person.csv`には各人の改善率・悪化率を保存した。平均改善があっても、特定の人を安定して悪化させるなら、そのリスクを別に扱う必要がある。

## 4．どの音声値が誤判定を押したか

誤分類率が高い4名と、改善率の高い別2名を診断対象として選び、それぞれ保存済み試行の代表例を調べた。この例の選択は説明用であり、モデルの性能評価や新しい条件選択には使っていない。

学習済み統合モデルは固定し、音声3特徴を学習側中央値（RobustScaler後の0）へ置いた参照と、本人の値を入力した結果を比較した。3特徴の全8部分集合を評価するexact Shapley分解で、「正解クラス確率−競合クラス確率」の変化を各特徴へ分配した。正は正解を支持、負は競合を支持する。集約重みの変化も含めて再計算し、寄与の合計が差と一致することを検算した。

|被験者|診断試行|正解|テキスト→統合|音声を中央値にした統合|主要な音声寄与|
|---|---:|---|---|---|---|
'''+ '\n'.join(caselines)+'''

この分解で分かるのはモデル内での数値的理由であり、本人が思い出せなかった・緊張した等の心理的理由や因果関係ではない。中央値へ置いた特徴の組合せが実在する発話を表すとも限らない。

また「テキストモデル→統合モデル」は再学習で係数・切片・尺度が変わる比較である。「中央値音声の統合→本人音声の統合」は同じ分類器内の入力変更である。両者を混ぜて、全ての改善・悪化を本人の音声値だけに帰属しない。

## 5．誤分類の理由として確認したこと・考えられること

具体例を複数分割で再確認した結果は、[誤分類要因の追加考察](誤分類要因_追加考察.md)に記載した。代表1回だけでなく、各人200分割ずつで音声寄与を確認している。

1. **モデル内の直接の理由**：正解より別のクラスへ高い確率を与えた。各人の予測確率・回答重み・Shapley寄与から、どの特徴がその向きを押したかを確認した。
2. **学習集団の影響**：同じ特徴値でも、学習側の補正統計・尺度・係数が異なるため判定が変わる。`training_peer_sensitivity.csv`は、ある学習者を含む／含まない時の誤分類率を診断した。ただし固定22名では他の人の構成も連動するので、特定の人の独立した因果効果とは言わない。
3. **特徴と目的のずれ**：現行の発話割合や発話時間は説明の正しさを直接表さない。短い無回答も高い発話割合になるなど、既知の測定・解釈上の問題がある。診断例の実際の文字起こしは`case_transcripts_for_review.csv`へ別保存した。文字起こしや内容ラベルを今回のモデル入力に追加してはいない。
4. **正解単位の違い**：正解は筆記総得点のクラスであり、その人の6回答が全て同程度の正答という意味ではない。各回答から同じ個人ラベルを推定するため、回答内容のばらつきと整合しないことがある。
5. **単なる境界問題だけか**：境界距離と誤分類率、同じ得点の人の予測方向を確認した。ただし境界を動かすと正解定義も変わるため、この結果を見てラベルを都合よく変えない。

特に1と保存済み結果は観測・計算で確認できること、3・4のどれが各人の主原因かという説明には採点・聴取の追加確認が必要なことを分ける。分類不能の心理的原因が確定したわけではない。

## 6．前回の追加8名不振と矛盾するか

今回の無作為分割は旧群・追加群を混ぜるため、追加群の人を評価する場合も追加群の他の人が学習へ入り得る。旧20名だけで学習して追加8名を判定する評価とは異なる。図4は構成による平均精度の違いを示すが、学習群と評価群の変化が同時に含まれる。

また、6人評価で高が多い回と中が多い回は難しさが同じではない。分割全体の平均だけでなく、各人・各クラスのRecallを確認する必要がある。追加群が不良データと判明した結果ではない。

## 7．時間・妥当性・今後の方針

'''+f'''{validation['trials']:,}分割・{validation['n_fits']:,}学習の学習推定時間は{timing['training_and_prediction_seconds']:.1f}秒（約{timing['training_and_prediction_seconds']/60:.1f}分）、1分割平均{timing['mean_training_prediction_seconds_per_split']:.4f}秒だった。これは既存特徴量を使った計算時間で、新規ASRや音声抽出・本報告の分析作成時間を含まない。全モデルの収束、最初の試行の再現、学習評価分離、確率・集約の整合、元の{validation['protected_files_unchanged']:,}ファイルの非変更を点検した。
'''+'''
同じ28名で過去に特徴・VADを探索した履歴は残っている。反復数を増やしても独立した被験者数は28名のままであり、分割が独立な新規実験になるわけではない。試行を独立として極小p値を出したり、最高100%だけを最終精度として採用したりしない。

今後は、誤分類が集中する人の測定・回答内容と得点のずれを優先して点検する。学習者の除外や閾値を、評価結果に合わせて選ぶ対策は採用しない。モデルを変更する場合は別の探索として記録し、最後は未使用の新規参加者で固定条件を評価する。

## 出力

- [図1 精度分布](figures/図1_精度分布.png)
- [図2 被験者別誤分類率](figures/図2_被験者別誤分類率.png)
- [図3 延べ混同行列](figures/図3_延べ混同行列.png)
- [図4 評価群構成と精度](figures/図4_評価群構成と精度.png)
- [全体集計](summary.csv)、[被験者別](participant_stability.csv)、[改善悪化](rescue_harm_by_person.csv)
- [個別診断](diagnostic_cases.csv)、[音声の寄与](diagnostic_audio_shapley.csv)、[各回答の確率](diagnostic_answer_probabilities.csv)
- [全分割](splits.csv)、[試行別指標](trial_metrics.csv)、[検証](validation.json)、[計測時間](timing.json)

全確率・回答確率・重み・係数は`predictions_and_models.npz`へ圧縮保存。pickle不要でNumPyから読み込める。図はPNG300dpi・PDF・SVG。再実行は新規出力先を用意し、`run.py --trials 20000`、`analyze.py`、`report.py`の順。上書き防止のため既存フォルダへの再実行は停止する。既存の音声・テキスト・ラベル・過去結果は編集しない。
'''
    md_new('反復22名学習6名評価_検証報告.md',text)
    print('Figures and detailed report created.',flush=True)


if __name__=='__main__':main()
