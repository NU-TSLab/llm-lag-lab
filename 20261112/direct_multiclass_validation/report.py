from run import *
os.environ['MPLCONFIGDIR']=str(HERE/'runtime_cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})


def main():
    m=pd.read_csv(HERE/'metrics.csv');p=pd.read_csv(HERE/'participant_predictions.csv')
    def pick(scope,family,spec,stage='fixed',model='nominal'):
        z=m[(m.scope==scope)&(m.family==family)&(m.spec==spec)&(m.stage==stage)&(m.model==model)]
        assert len(z)==1
        return z.iloc[0]
    def table(stage='fixed',model='nominal'):
        lines=['|評価|入力|3分類：正解率／Macro-F1|4分類：正解率／Macro-F1|5分類：正解率／Macro-F1|','|---|---|---:|---:|---:|']
        for scope,label in [('all28_LOPO','28名LOPO'),('old20_to_new8','旧20名→追加8名')]:
            for family in FAMILIES:
                cells=[]
                for spec in MAIN:
                    r=pick(scope,family,spec,stage,model)
                    cells.append(f'{int(r.correct)}/{int(r.n)}（{100*r.accuracy:.1f}%）／{r.macro_f1:.3f}')
                lines.append('|'+label+'|'+{'text':'テキスト','audio':'音声','fusion':'統合'}[family]+'|'+'|'.join(cells)+'|')
        return '\n'.join(lines)
    colors=['#718c9a','#408ca8','#174f72']
    for stage,stagejp in [('fixed','固定C'),('tuned','学習側C選択')]:
        fig,axes=plt.subplots(3,2,figsize=(11,12))
        for i,(family,label) in enumerate([('text','テキスト'),('audio','音声'),('fusion','統合')]):
            for j,(scope,title) in enumerate([('all28_LOPO','28名LOPO'),('old20_to_new8','旧20名→追加8名')]):
                ax=axes[i,j]
                for k,spec in enumerate(MAIN):
                    r=pick(scope,family,spec,stage)
                    ax.bar(k,100*r.accuracy,color=colors[k],width=.6)
                    ax.text(k,100*r.accuracy+2,f'{int(r.correct)}/{int(r.n)}',ha='center')
                ax.set_xticks(range(3),['3分類','4分類','5分類']);ax.set_ylim(0,105);ax.set_ylabel('各分類そのもののAccuracy（%）')
                ax.set_title(label+'：'+title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        fig.suptitle('直接3・4・5分類の正解率（通常LR・'+stagejp+'）',fontsize=15)
        fig.text(.5,.015,'3分類へ戻さない比較。分類数で正解の定義が異なるため、同一課題の改善率とは扱わない。\nクラス均等重み・各分類の確率で6回答を加重平均。追加8名は探索済み。',ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.07,1,.96),h_pad=3)
        for ext in ['png','pdf','svg']:fig.savefig(new_path(f'figures/直接分類_正解率_{stagejp}.{ext}'),dpi=300,bbox_inches='tight')
        plt.close(fig)
        fig,axes=plt.subplots(3,2,figsize=(12,15))
        for i,spec in enumerate(MAIN):
            edges=MAIN[spec][0];labels=[f'{int(edges[0])}点未満']+[f'{int(a)}〜{int(b)}点未満' for a,b in zip(edges[:-1],edges[1:])]+[f'{int(edges[-1])}点以上']
            for j,(scope,title) in enumerate([('all28_LOPO','28名LOPO'),('old20_to_new8','旧20名→追加8名')]):
                ax=axes[i,j];r=pick(scope,'fusion',spec,stage);cm=np.array(json.loads(r.cm));k=len(cm);vmax=max(1,cm.max())
                ax.imshow(cm,cmap='Blues',vmin=0,vmax=vmax)
                for a0 in range(k):
                    for b0 in range(k):ax.text(b0,a0,str(cm[a0,b0]),ha='center',va='center',fontsize=12,color='white' if cm[a0,b0]>vmax/2 else 'black')
                ax.set_xticks(range(k),labels,rotation=25,ha='right',fontsize=8);ax.set_yticks(range(k),labels,fontsize=8)
                ax.set_xlabel('予測した得点帯');ax.set_ylabel('正解の得点帯')
                ax.set_title(f'{title}・{k}分類：{int(r.correct)}/{int(r.n)}名',fontsize=11)
        fig.suptitle('統合モデルの直接分類・混同行列（通常LR・'+stagejp+'）',fontsize=15)
        fig.text(.5,.012,'各行が正解、各列が予測。元3分類への合算なし。追加群の高得点帯には正解例がない。',ha='center')
        fig.tight_layout(rect=(0,.05,1,.96),h_pad=5,w_pad=3)
        for ext in ['png','pdf','svg']:fig.savefig(new_path(f'figures/直接分類_統合混同行列_{stagejp}.{ext}'),dpi=300,bbox_inches='tight')
        plt.close(fig)
    cases=[]
    for scope in ['all28_LOPO','old20_to_new8']:
        for spec in ['k4','k5']:
            z=p[(p.scope==scope)&(p.family=='fusion')&(p.model=='nominal')&(p.spec==spec)&(p.stage=='fixed')]
            for r in z.itertuples():
                cases.append(dict(scope=scope,spec=spec,participant_id=r.participant_id,score=r.official_score,
                    truth=r.truth,predicted=r.predicted,correct=r.truth==r.predicted))
    csv_new('direct_fine_cases.csv',cases)
    text=f'''# 3分類・4分類・5分類そのものの直接比較

実施日：2026年11月12日。対象28名・168回答。これは前回の「細分類→3分類へ戻す」実験ではなく、各段階の正解をそのまま当てる新しい検証である。

## 概要：何を明らかにしたかったか

3段階という分類方法が誤分類の原因なのかを調べるため、ペーパーテスト得点を4・5段階に分けた場合に、それぞれの段階を直接分類できるかを確認した。細分類の予測確率を低・中・高へ合算する処理は一切行わなかった。

## 概要：手法と実施内容

文章難易度・専門語彙難易度のテキスト2特徴、発声待ち時間・内部発話割合・平均連続発話時間の音声3特徴、合計5特徴の統合を比較した。通常の多クラスロジスティック回帰を主比較とし、得点帯の順序を考慮する比例オッズ型の順序ロジスティック回帰も確認した。

各被験者の6回答は、その分類数Kで算出した予測確率を確信度加重平均して最終判定した。各クラスを均等に重視するbalancedの学習重みを全Kに適用した。主比較はC=0.1で固定し、補助比較は学習側のLOPOだけでCを選んだ。

## 概要：結果（通常LR・固定C=0.1）

{table()}

この表の4分類は4分類の正解、5分類は5分類の正解との一致である。全ての列を元3分類で評価した前回の表とは意味が違う。

## 概要：結果の解釈

統合・固定Cの正解人数は、28名LOPOでは3分類23名、4分類18名、5分類15名となった。旧20名→追加8名では全て4名で、同じP007・P008・P017・P018だけが正解だった。3分類で誤った人が4・5分類の細かい正解へ変わった例は、両評価ともなかった。

全28名の中得点帯9名について、3分類で正解したのは5名だが、4・5分類で該当する細得点帯まで正しく当てたのは3名だった。高得点帯は全て7/7名のままだった。従って高得点帯の識別を保つ一方、低・中の内部を分ける難しさが新たに加わったと解釈できる。元の3分類と細分類では正解要件が異なる点に注意する。

分類数を増やしても同じ特徴から得られる情報自体は増えない。細分化は識別する必要のあるクラスを増やし、一クラス当たりの学習人数を減らす。結果の増減は各表・混同行列の通りだが、分類数が異なると正解定義と難易度が異なるため、正解率の差をそのまま同一課題の改善・悪化とは呼ばない。特に4・5分類は教育的に検証した能力ラベルではなく、得点帯の探索的な定義である。

## 1．正解ラベルの定義と人数

|分類数|得点帯|全28名|旧20名|追加8名|
|---|---|---|---|---|
|3|36未満／36〜56未満／56以上|12・9・7|7・6・7|5・3・0|
|4|36未満／36〜44未満／44〜56未満／56以上|12・4・5・7|7・2・4・7|5・2・1・0|
|5|28未満／28〜36未満／36〜44未満／44〜56未満／56以上|5・7・4・5・7|5・2・2・4・7|0・5・2・1・0|

境界上は上側。元の正式得点やラベルファイルは変更していない。28・44点は今回の細分類定義を前回とそろえるため使った探索的な境界であり、最高精度になるよう新しく選んだものではない。

なお、元36・56点を残した定義である。「元の境界をまたぐクラス」の効果をこの結果で検証済みとはしない。直近の依頼に従い、今回は分類そのものを4・5段階へ変更した効果を主眼とした。

## 2．学習・評価の具体的手順

1. 28名LOPOでは評価1名の6回答を全て除き、他27名で学習する。旧20名→追加8名では旧20名だけで学習する。
2. 基準音声との安定化相対差、質問別中央値補正、欠損の中央値補完、RobustScalerは既存の処理を再利用し、学習側でだけ統計量を求める。
3. 学習回答に、そのK分類での重み `学習回答数/(K×該当クラスの学習回答数)` を設定する。同じルールだが、細分類になると元の低・中・高への総重みも変わる。これを前回の元3クラス固定重みと混同しない。
4. LRのK個の出力確率を回答ごとに計算。最大確率と2番目の差を重みとし、下限0.05、1人の6回答内で和1へ正規化する。加重平均後のK確率の最大クラスを最終判定する。
5. Cを選ぶ比較は0.1・0.03・0.3・1から、学習被験者内のLOPOでK分類のMacro-F1、Balanced Accuracy、Accuracyの順に選ぶ。評価被験者の結果は選択に使わない。

被験者の得点ラベルを各回答の学習ラベルとして使用するため、今回も「口頭回答1件の正誤」を直接評価する実験ではない。発声待ち時間もカット後の録音開始からの自動検出値であり、真の質問終了後潜時とは断定しない。

## 3．学習側でCを選んだ結果（通常LR）

{table(stage='tuned')}

固定Cと異なる場合は、分類数の効果に加え、学習側の条件選択による影響がある。追加8名で結果が良かった条件を後から最終条件に採用する比較ではない。

## 4．順序を使う分類器でも比較した結果

順序ロジスティック回帰は、各境界に共通の係数と順序付き閾値を同時推定する比例オッズモデル。前回検証済みの実装を再利用した。

固定C：

{table(model='ordinal')}

学習側C選択：

{table(stage='tuned',model='ordinal')}

この一種類の順序モデルの結果から、全ての順序分類方法の優劣は結論できない。

## 5．「なぜ分類できないか」の確認方法と限界

混同行列では、各段階へ何人が流れたかを確認する。中を二つに分けた場合、36〜44点未満と44〜56点未満をどの程度分けられたかが重要である。高や低だけを当てて高いAccuracyになっても、中間帯の識別を確立したことにはならない。

元の特徴は同じままであり、ラベルの細分化が新たな知識情報を与えるわけではない。一方、旧20名で2名しかいない帯は、学習側のさらに小さい分割で1名となる場合がある。個人固有の話し方と得点帯に共通する違いを区別しにくい可能性がある。群間の人数構成も異なるが、これらは成績の原因を単独で確定した証拠ではない。

追加群には高の正解例がなく、5分類では最下位帯もない。Macro-F1はKクラスを固定し、正解がないクラスのF1を0として計算した。従って追加8名のMacro-F1にはこの欠落の影響もある。Balanced Accuracyは正解例の存在するクラスだけで平均。各指標を混同せず、人数・クラス別Recallと合わせて見る。

`metrics.csv`には、学習側最多クラスだけを予測する基準、クラス別Recall、1段階以内の誤りの割合、段階番号MAEも保存した。1段階以内という指標もKにより得点幅が違い、K間でそのまま同等の誤差とは扱わない。

追加8名と全28名は過去に繰り返し探索済みであり、独立最終評価ではない。今回の学習・評価の分離は、過去の特徴・VAD探索履歴を消すものではない。新規被験者の性能保証や、全分類方法の最適性の証明には使わない。

## 6．図と出力

- [固定Cの正解率](figures/直接分類_正解率_固定C.png)
- [固定Cの統合混同行列](figures/直接分類_統合混同行列_固定C.png)
- [C選択時の正解率](figures/直接分類_正解率_学習側C選択.png)
- [C選択時の統合混同行列](figures/直接分類_統合混同行列_学習側C選択.png)
- [全指標](metrics.csv)、[被験者別予測](participant_predictions.csv)、[細分類の正誤一覧](direct_fine_cases.csv)
- [C選択の内側結果](inner_scores.csv)、[選択したC](selected_C.csv)、[最終検証](validation.json)

図はPNG300dpi・PDF・SVG。再実行コードはrun.py・report.pyで、前回のexperiment.py・ordinal_model.pyと旧特徴処理を読み取り再利用する。既存の元データ・正解ラベル・過去結果は編集しない。run.pyは専用フォルダへ排他作成するため、再実行はスクリプトを別の新規フォルダへ複製してから、出力先指定HEREとimport元が適切なことを確認して行う。依存環境は既存rakuten-env、追加のDB・LLM呼出しなし。
'''
    md_new('直接3・4・5分類_検証報告.md',text)
    print(table(),flush=True)


if __name__=='__main__':main()
