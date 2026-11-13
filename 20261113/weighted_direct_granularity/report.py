from analyze import *
os.environ['MPLCONFIGDIR']=str(OUT/'runtime_cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})
MODEL_NAMES={'text':'テキストのみ','audio3':'音声3特徴','fusion3':'テキスト＋音声3特徴','ratio':'内部発話割合のみ','fusion_ratio':'テキスト＋内部発話割合'}


def pick(m,scope,scheme,k,model):
    r=m[(m.scope==scope)&(m.scheme==scheme)&(m.k==k)&(m.model==model)];assert len(r)==1;return r.iloc[0]


def save(fig,name,note):
    fig.text(.5,.015,note,ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.09,1,.94),h_pad=5,w_pad=2)
    for ext in ['png','pdf','svg']:fig.savefig(exclusive(f'figures/{name}.{ext}'),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def main():
    m=pd.read_csv(OUT/'metrics.csv');missing=pd.read_csv(OUT/'missing_training_classes.csv');lopo=pd.read_csv(OUT/'LOPO28_predictions.csv')
    for scheme,schemejp in [('weighted_all28','全28名で配点を定義'),('weighted_train_only','学習側だけで配点を定義')]:
        fig,axes=plt.subplots(1,2,figsize=(12.5,5.3))
        for ax,scope,title in zip(axes,['LOPO28','holdout22_6'],['28名LOPO','22名学習・6名評価の平均（20,000分割）']):
            for j,k in enumerate([3,4,5]):
                rs=[pick(m,scope,scheme,k,model) for model in MODELS];ax.bar(np.arange(5)+(j-1)*.25,[100*r.accuracy for r in rs],width=.24,label=f'{k}分類',color=['#a5b2ba','#5a9cb4','#1d6084'][j])
            ax.set_xticks(range(5),['テキスト','音声3','統合3','発話割合','統合1'],rotation=15);ax.set_ylabel('各分類そのもののAccuracy（%）');ax.set_ylim(0,105);ax.set_title(title,fontsize=11);ax.legend(fontsize=9);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        fig.suptitle('再採点後の直接3・4・5分類：'+schemejp,fontsize=14)
        save(fig,f'精度比較_{scheme}','3分類へ戻さない直接分類。分類数で正解定義・クラス構成・難易度が異なる。\n内部発話割合1特徴と、従来3音声特徴を比較。同じ被験者分割・固定LR C=0.1。')
        for scope,scopejp in [('LOPO28','28名LOPO'),('holdout22_6','22名学習6名評価')]:
            fig,axes=plt.subplots(3,3,figsize=(13.5,15.0))
            for row,k in enumerate([3,4,5]):
                for col,model in enumerate(['text','audio3','fusion3']):
                    r=pick(m,scope,scheme,k,model);cm=np.array(json.loads(r.cm));normalized=scope=='holdout22_6'
                    values=100*cm/cm.sum(1,keepdims=True) if normalized else cm;vmax=100 if normalized else 19
                    ax=axes[row,col];ax.imshow(values,cmap='Blues',vmin=0,vmax=vmax)
                    for i in range(k):
                        for j in range(k):ax.text(j,i,f'{values[i,j]:.1f}%' if normalized else str(cm[i,j]),ha='center',va='center',fontsize=10 if k==5 else 12,color='white' if values[i,j]>vmax*.55 else 'black')
                    ax.set_xticks(range(k),NAMES[k],fontsize=10);ax.set_yticks(range(k),NAMES[k],fontsize=10);ax.set_xlabel('予測');ax.set_ylabel(f'{k}分類・正解')
                    acc=f'{r.correct}/28名' if not normalized else f'平均{100*r.accuracy:.1f}%'
                    ax.set_title(MODEL_NAMES[model]+'\n'+acc,fontsize=11)
            fig.suptitle('直接3・4・5分類の混同行列：'+scopejp+'\n'+schemejp,fontsize=15)
            save(fig,f'混同行列_{scope}_{scheme}','行＝正解、列＝予測。'+('数値は人数。' if scope=='LOPO28' else '数値は行内割合。同じ28名を反復評価。')+'\n細分類の予測確率を元3分類へ合算していない。内部発話割合単独の詳細値はCSVに保存。')
    def table(scope,scheme='weighted_all28',withf1=False):
        lines=['|入力条件|3分類|4分類|5分類|','|---|---:|---:|---:|']
        for model in MODELS:
            cells=[]
            for k in [3,4,5]:
                r=pick(m,scope,scheme,k,model)
                cells.append(f'{r.macro_f1:.3f}' if withf1 else f'{int(r.correct)}/28名・{100*r.accuracy:.1f}%' if scope=='LOPO28' else f'{100*r.accuracy:.1f}%')
            lines.append('|'+MODEL_NAMES[model]+'|'+'|'.join(cells)+'|')
        return '\n'.join(lines)
    cases=lopo[(lopo.scheme=='weighted_all28')&(lopo.model=='fusion3')]
    a=cases[cases.k==3].set_index('participant_id');case_lines=[]
    for k in [4,5]:
        b=cases[cases.k==k].set_index('participant_id');changed=a.index[a.correct.ne(b.correct)]
        for pid in changed:case_lines.append(f'|{pid}|{k}|{a.loc[pid,"truth"]}→{a.loc[pid,"predicted"]}|{b.loc[pid,"truth"]}→{b.loc[pid,"predicted"]}|')
    text=f'''# 再採点後の4分類・5分類そのものの直接推定

実施日：2026年11月13日。対象：正答率に応じて再採点した28名・168回答。前回作成した点数・問題配点・正解ファイル・元音声は変更していない。

## まず概要

### 何を明らかにしたかったか

再採点得点の3分類を4・5分類へ細分化すると、それぞれの得点帯そのものをどれだけ正しく推定できるかを確認した。細かく学習した確率を3分類へ戻す実験ではなく、最終出力も4分類・5分類である。

### 方法と実施内容

従来と同じ得点境界36・56点を残し、4分類では中を44点で、5分類では低を28点でも分けた。境界は以前の直接細分類実験にそろえて結果を見る前に固定し、等幅・等人数への分割ではない。テキスト2特徴、従来3音声特徴、内部発話割合1特徴および各統合を、同じL2多クラスロジスティック回帰C=0.1で比較した。

28名LOPOと前回と同じ20,000通りの無作為22名学習・6名評価を使用した。回答・基準の補正、欠損補完、RobustScalerは学習側のみ。各回答からK個のクラス確率を出し、そのK分類の上位2確率差（最低0.05）を重みとして6回答を集約した。3分類の予測は前回と完全一致することを確認した。

### 主結果：全28名から作った配点を固定

28名LOPO：

{table('LOPO28')}

22名学習・6名評価の平均：

{table('holdout22_6')}

### 分かったこと・考察

統合3特徴の直接分類はLOPOで75.0%→71.4%→57.1%、22/6平均で73.4%→66.9%→55.2%となった。今回の境界・特徴・固定モデルでは、細分化による全体正解率の向上は確認できなかった。

ただし、分類数が増えると正解の条件と難易度も変わる。5分類で低1と低2を取り違えた場合は、元の3分類では低として正しい場合がある。従って正解率の低下を全て「元の理解度も分からなくなった」と説明しない。一方、今回の中得点帯の細分化は実際にうまく識別できていなかった。

## 1．得点帯の定義と人数

|分類数|得点帯（左から順）|全28名の人数|
|---|---|---|
|3|36未満／36〜56未満／56以上|19・7・2|
|4|36未満／36〜44未満／44〜56未満／56以上|19・3・4・2|
|5|28未満／28〜36未満／36〜44未満／44〜56未満／56以上|15・4・3・4・2|

3分類の表示名は低・中・高、4分類は低・中低・中高・高、5分類は低1・低2・中低・中高・高とした。境界上は上側へ含め、丸め前の得点で分類した。表示名は得点帯を説明するための名前であり、心理的な理解状態を教育学的に検証して命名したものではない。

採点は前回の平滑化正答率逆数による100点満点をそのまま使用。今回は点数の再計算や難易度重みの変更をしていない。3・4・5分類の一覧は[別保存のExcel](再採点_4分類5分類_ラベル一覧.xlsx)と[CSV](再採点得点_3_4_5分類ラベル.csv)。CSVのlabel3〜label5は内部コード0始まりで、Excelには名称を記載した。

## 2．モデルと比較条件

- テキストは文章難易度・専門語彙難易度。
- 音声3特徴は発声待ち時間・平均連続発話時間・内部発話割合。
- 単独音声特徴はユーザー指定の内部発話割合。平均連続発話時間単独ではない。
- 単独の場合も3特徴と同じ基準音声相対差・質問別中央値補正を使い、他の音声2列だけを外した。
- 各Kで学習側に存在するクラスを均等に重視するbalanced相当の重みを使用。規則は共通だが、Kが変わると元の低・中・高への総重みも変わる。元3クラスの重みを固定する実験ではない。
- 分類器とCは固定し、より良い結果が出る境界・C・分割の探索はしていない。
- 学習にないクラスの確率は0。学習者が1クラスのみの場合はそのクラスだけの定数予測。該当分割を削除しない。

## 3．正解率以外の評価

LOPOのMacro-F1：

{table('LOPO28',withf1=True)}

22/6の延べ予測を合計したMacro-F1：

{table('holdout22_6',withf1=True)}

全クラスを固定し、正解例のないクラスのF1は0で計算した。各分割Macro-F1の平均と、延べ混同行列からのMacro-F1は同じではない。後者を表に示し、前者はmetrics.csvに別列で保存した。繰返し評価の延べ回数は独立した人数ではない。

学習側の最多クラスだけを答える基準は、3・4分類では28名中19名＝67.9%、5分類では15名＝53.6%。低の多数派の正解だけでも高いAccuracyになるため、中低・中高のRecallも確認する。

## 4．どの得点帯を取り違えたか

統合3特徴のLOPOでは、3分類は低19/19名、中1/7名、高1/2名。4分類は低19/19名、中低0/3名、中高0/4名、高1/2名。5分類は低1が12/15名、低2が3/4名、中低0/3名、中高0/4名、高1/2名だった。

つまり、4・5分類では中の2帯の正解がどちらも0名であり、「中を分けたことで違いを捉えられた」と言える結果ではなかった。22/6の統合3特徴でも中低Recallは4分類0.38%、5分類0.71%、中高Recallは4分類5.70%、5分類4.96%だった。

3分類と細分類で正誤が変わったLOPOの統合例：

|被験者|細分類数|3分類での正解→予測|細分類での正解→予測|
|---|---:|---|---|
'''+ '\n'.join(case_lines)+f'''

LOPOでは、3分類で誤っていた人が4・5分類の正しい細得点帯へ変わった例はなかった。22/6ではそのような例も一部あったが、逆方向の変化もあり、平均性能の更新にはならなかった。正誤比較の全件数はcorrectness_changes_different_tasks.csv。

## 5．分類できなかった理由について言えること

観測上確認できたのは、中の細得点帯の識別が弱いことと、一部の低内部の取り違えが増えたこと。細分化しても入力情報そのものは増えず、学習人数が各帯3名・4名・2名などへ減った。現在の特徴ではその違いを捉えきれないこと、少数クラスの学習が不安定なことが考えられる。

ただし、特徴不足・人数不足・新しい採点基準の妥当性のどれが主原因かは、この実験だけでは分離できない。心理的な理解の因果関係も証明していない。特に難問への重み付けで新しく中となった人の話し方が、その得点帯と対応するとは限らない。

今回の逆数配点や36・44・56点等の境界自体は探索的な定義であり、絶対的な能力境界ではない。細分類の人数を均等にする、元の36・56点をまたぐ別の得点帯を作る、等幅で区切る場合の結論は今回の結果ではない。

## 6．学習者だけで配点を作る追加検証

前回と同様、分割ごとの学習27名または22名だけから作った配点・得点を使う別分析も実施した。評価対象者は配点推定にも含めないが、その分、同じ人の正解ラベルが分割で変わる。

LOPO：

{table('LOPO28','weighted_train_only')}

22/6平均：

{table('holdout22_6','weighted_train_only')}

この分析の統合3特徴も、4分類64.3%・5分類46.4%（LOPO）、4分類62.1%・5分類51.9%（22/6平均）で、3分類を上回らなかった。ただし、全28名で配点を作る主比較との正解率差を、そのまま情報漏洩の効果量とはしない。両者は正解の定義自体も異なるためである。

## 7．学習クラスの欠落

全28名配点での22/6は、3分類780回、4分類906回、5分類920回で学習側に少なくとも一つのクラスがなかった。高は2名しかいないため、2名とも評価へ入る分割では高を学習できない。追加の細帯にも同様の欠落が起きる。

学習者だけで配点を作る場合は、欠落のある分割が3分類2,804回、4分類3,441回、5分類3,821回だった。これらの分割は削除せず全て報告した。詳細はmissing_training_classes.csv。

## 8．次にどう扱うか

今回の範囲では、再採点後の4・5分類を採用する根拠は得られなかった。だから全ての4・5分類が無効という結論でもない。分類数をさらに増やす前に、得点帯が何を意味するか、少数帯を識別できる情報と人数があるかを確認する必要がある。

同じ28名は既に特徴・VAD探索に使われている。LOPOと分割内の前処理分離は確認したが、未使用の独立最終評価には戻らない。20,000通りを20,000人の新規データとして扱わず、最高値だけで方式を選ばない。

## 成果物

- [ラベルExcel](再採点_4分類5分類_ラベル一覧.xlsx)
- [主比較の精度図](figures/精度比較_weighted_all28.png)
- [主比較LOPO混同行列](figures/混同行列_LOPO28_weighted_all28.png)
- [主比較22/6混同行列](figures/混同行列_holdout22_6_weighted_all28.png)
- [追加検証の精度図](figures/精度比較_weighted_train_only.png)
- [全指標](metrics.csv)、[クラス別Recall](per_class_metrics.csv)、[被験者別](participant_metrics.csv)、[LOPO全予測](LOPO28_predictions.csv)

画像はPNG300dpi・PDF・SVG。混同行列の図はテキスト・音声3特徴・その統合を表示し、内部発話割合1特徴の混同行列はmetrics.csvへ同様に保存した。必要なら同CSVから追加作図できる。

新規コードはvalidate.py・analyze.py・report.py・verify.py。既存の特徴・前処理実装と再採点得点を読み取り再利用。新規音声抽出・文字起こし・DB・LLM呼び出し・追加インストールは行っていない。再実行は新しい出力先を用意し、既存rakuten-envでvalidate.py --workers 12、analyze.py、report.py、verify.pyの順。既存出力へ再実行すると排他作成で停止する。
'''
    mdnew('再採点後_直接4分類5分類_検証報告.md',text)
    print('Report and six figures created.',flush=True)


if __name__=='__main__':main()
