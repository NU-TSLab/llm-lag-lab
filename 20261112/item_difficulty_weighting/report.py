from run import *
os.environ['MPLCONFIGDIR']=str(HERE/'runtime_cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})
NAMES={'text':'テキストのみ','audio3':'音声3特徴','fusion3':'テキスト＋音声3特徴','audio1':'内部発話割合のみ','fusion1':'テキスト＋内部発話割合'}


def pick(m,scope,scheme,model):
    z=m[(m.scope==scope)&(m.scheme==scheme)&(m.model==model)];assert len(z)==1
    return z.iloc[0]


def save(fig,name,note):
    fig.text(.5,.012,note,ha='center',fontsize=9);fig.tight_layout(rect=(0,.08,1,.94),h_pad=4,w_pad=2)
    for ext in ['png','pdf','svg']:fig.savefig(new_path(f'figures/{name}.{ext}'),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def main():
    m=pd.read_csv(HERE/'metrics_final.csv');items=pd.read_csv(HERE/'問題別正答率と新配点.csv');people=pd.read_csv(HERE/'再採点_全28名.csv')
    diag=json.loads((HERE/'score_diagnostics.json').read_text());stats=pd.read_csv(HERE/'scoring_class_support_by_fold.csv')
    fig,ax=plt.subplots(figsize=(8,10));it=items.sort_values(['points','item'],ascending=[False,True]).reset_index(drop=True)
    ax.barh(np.arange(25),it.points,color='#2c7896');ax.invert_yaxis();ax.set_yticks(range(25),[f'問{int(r.item)}（正答{int(r.n_correct)}/28名）' for r in it.itertuples()],fontsize=9)
    for i,r in it.iterrows():ax.text(r.points+.10,i,f'{r.points:.2f}点',va='center',fontsize=9)
    ax.set_xlim(0,11.5);ax.set_xlabel('正解時の配点（点）');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('図1　正答率が低い問題ほど高い配点に変更',fontsize=15)
    save(fig,'図1_問題別の新配点','★考慮無し・28名25問。平滑化正答率の逆数を、配点合計100点へ正規化。\n難しい問題が理解度をよく識別することを証明した配点ではない。')
    fig,ax=plt.subplots(figsize=(6,5.5));cm=np.array(diag['old_new_label_transition']);ax.imshow(cm,cmap='Blues',vmin=0,vmax=12)
    for i in range(3):
        for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=23,color='white' if cm[i,j]>6 else 'black')
    ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS);ax.set_xlabel('再採点によるラベル');ax.set_ylabel('元のラベル')
    fig.suptitle('図2　再採点で12名の正解ラベルが変化',fontsize=14)
    save(fig,'図2_正解ラベルの変化','低・中・高の境界は36点・56点に固定。新ラベルは低19・中7・高2名。\nモデル予測の混同行列ではなく、採点方法間のラベル対応表。')
    fig,axes=plt.subplots(2,3,figsize=(12.2,9.7))
    for row,models in enumerate([['text','audio3','fusion3'],['text','audio1','fusion1']]):
        for col,model in enumerate(models):
            r=pick(m,'LOPO28','weighted_all28',model);cm=np.array(json.loads(r.cm));ax=axes[row,col];ax.imshow(cm,cmap='Blues',vmin=0,vmax=19)
            for i in range(3):
                for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=20,color='white' if cm[i,j]>9.5 else 'black')
            ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS);ax.set_xlabel('予測');ax.set_ylabel('正解')
            ax.set_title(NAMES[model]+f'\n{r.correct}/28名（{100*r.accuracy:.1f}%）',fontsize=11)
    fig.suptitle('図3　再採点ラベルでの28名LOPO・混同行列',fontsize=15)
    save(fig,'図3_再採点28名LOPO_混同行列','行＝新しい得点ラベル、列＝推定。上段は音声3特徴、下段は内部発話割合1特徴。\nテキストのみは共通の比較対象。全28名で推定した配点を使用した記述的検証。')
    fig,axes=plt.subplots(1,2,figsize=(12.2,5.2))
    for ax,scope,title in zip(axes,['LOPO28','holdout22_6'],['28名LOPO','無作為22名学習・6名評価の平均']):
        for j,scheme in enumerate(['original','weighted_all28','weighted_train_only']):
            rows=[pick(m,scope,scheme,model) for model in MODELS];vals=[100*r.accuracy for r in rows]
            ax.bar(np.arange(5)+(j-1)*.25,vals,width=.24,label=['元の採点','28名で配点推定','学習側だけで配点推定'][j],color=['#a4b2ba','#2e7a99','#d29361'][j])
        ax.set_xticks(range(5),['テキスト','音声3','統合3','発話割合','統合1'],rotation=20);ax.set_ylim(0,105);ax.set_ylabel('Accuracy（%）');ax.set_title(title,fontsize=11);ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('図4　採点方式と入力条件による正解率の変化',fontsize=15)
    save(fig,'図4_採点方式と精度比較','採点方式間では正解ラベル・クラス構成が異なるため、棒の差を純粋なモデル改善としない。\n22/6は同じ20,000分割。独立した新規被験者ではない。')
    fig,axes=plt.subplots(1,3,figsize=(12.2,5.1))
    for ax,model in zip(axes,['text','audio3','fusion3']):
        r=pick(m,'holdout22_6','weighted_all28',model);cm=np.array(json.loads(r.cm));pct=100*cm/cm.sum(1,keepdims=True);ax.imshow(pct,cmap='Blues',vmin=0,vmax=100)
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{pct[i,j]:.1f}%',ha='center',va='center',fontsize=16,color='white' if pct[i,j]>55 else 'black')
        ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS);ax.set_xlabel('予測');ax.set_ylabel('正解');ax.set_title(NAMES[model])
    fig.suptitle('図5　再採点ラベル・22/6反復評価の延べ混同行列',fontsize=14)
    save(fig,'図5_22名学習6名評価_延べ混同行列','行内割合。全28名から推定した配点、20,000分割を集計。\n同じ人を繰り返し評価しており、延べ評価を独立人数として扱わない。')
    def table(scheme):
        lines=['|入力条件|28名LOPO：正解数・Accuracy|同Macro-F1|22/6平均Accuracy|延べ予測Macro-F1|','|---|---:|---:|---:|---:|']
        for model in MODELS:
            a=pick(m,'LOPO28',scheme,model);b=pick(m,'holdout22_6',scheme,model)
            lines.append(f'|{NAMES[model]}|{a.correct}/28・{100*a.accuracy:.1f}%|{a.macro_f1:.3f}|{100*b.accuracy:.1f}%|{b.macro_f1:.3f}|')
        return '\n'.join(lines)
    scorelines=['|ID|元点数・クラス|再採点点数・クラス|','|---|---|---|']
    for _,r in people.iterrows():scorelines.append(f'|{r.participant_id}|{r["元点数"]:.0f}・{r["元クラスタ"]}|{r["再採点点数"]:.2f}・{r["新クラスタ"]}|')
    support=pick(m,'holdout22_6','weighted_all28','fusion3');strict=pick(m,'holdout22_6','weighted_train_only','fusion3')
    b=stats[(stats.scope=='holdout22_6')&(stats.scheme=='weighted_train_only')]
    text=f'''# 正答率を考慮した再採点と理解度分類の検証

実施日：2026年11月12日。正式採点は「テスト採点.xlsx」の「★考慮無し」。28名×25問の○・×を使用。元Excel・元スコア・元ラベル・既存モデル・過去結果は編集していない。

## まず目的・方法・結果・考察

### 何を明らかにしたかったか

難しい問題の正解に高い点を与えた得点を作ると、理解度ラベルと分類結果がどう変わるかを確認した。音声は、従来3特徴（発声待ち時間・平均連続発話時間・内部発話割合）と、ユーザーが明示した内部発話割合1特徴を比較した。平均連続発話時間単独の検証ではない。

### 方法と実施内容

各問題の平滑化正答率の逆数で配点し、配点の合計を100点にそろえた。表示丸め前の新得点から、従来と同じ36点・56点の境界で低・中・高へ分類した。分類器はL2正則化付き多クラスロジスティック回帰C=0.1。各回答の確率を計算し、同じ人の6回答を確信度加重平均した。

28名LOPOと、前回と同じ20,000通りの22名学習・6名評価で比較した。特徴の補正・尺度化は学習側だけで計算する。正解基準の作り方による影響を区別するため、①全28名の正誤で新配点を作って固定する比較、②その回の学習者だけで配点を作り、学習・評価の両方へ適用する追加比較を行った。

### 結果：全28名で配点を定義した新ラベル

{table('weighted_all28')}

新ラベルは低19名・中7名・高2名となり、12名のクラスが変わった。全員低と予測する単純基準は28名で19/28名＝67.9%、反復22/6でも平均67.9%である。音声3特徴と統合3特徴の75.0%は、この基準を上回るが、内部発話割合のみの53.6%と統合1特徴の57.1%は下回った。

### 考察

再採点によって、元のモデルが低と誤った人が新ラベルでは低になる例があり、正解の定義そのものが大きく変わった。一方、元は高だった人の多くが中へ移り、別の誤分類も生まれた。採点変更による正解率の差を、モデルが知識を以前より正しく測れた証拠とはしない。

同じ新ラベルで比較すると、内部発話割合だけより、従来3特徴を使う方が良かった。しかし、中理解度の識別は十分ではなく、配点の変更だけでは課題は解消しなかった。新採点が本来の理解度の妥当な正解基準かは、問題内容と識別力も含めた検討が必要である。

## 1．配点の具体的な式

正答人数をc、正答率を推定する人数をnとする。

```
平滑化正答率 p = (c+1)/(n+2)
重み w = 1/p
各問題の配点 a = 100*w / 全25問のwの合計
被験者の得点 S = 正解した各問題のaの合計
```

平滑化は、学習者が少ない分割である問題の正答者が0名になっても、重みが無限大にならないための処理である。同じ人数で計算する限り、cが少ない問題ほど配点が高い。これ以外の複数の重みから分類精度が良かったものを選ぶ探索は行っていない。

全28名での具体例：

- 問1：正答22/28名（78.6%）→正解時1.64点。
- 問15・問24：正答3/28名（10.7%）→正解時は各9.45点。
- 問6：正答4/28名（14.3%）→7.56点。

全問正解なら100点。旧採点は1問4点。今回の採点は「問題の難しさに応じて重くする」という目的を満たす一つの明示的ルールであり、項目反応理論（IRT）による能力値でも、最適・唯一の方法でもない。新しい尺度に旧境界をそのまま適用する教育的妥当性は未検証である。

## 2．再採点した28名の一覧

'''+ '\n'.join(scorelines)+f'''

点数の表示は小数点以下2桁だが、クラスは丸め前の値で判定した。匿名IDと実際の参加者IDの対応は[再採点CSV](再採点_全28名.csv)、[新規Excel](再採点_一覧.xlsx)に記録した。元データへの上書きはしていない。

元の低12名は全員低のまま、元の中9名のうち7名が低、元の高7名のうち5名が中へ移った。順位相関は元得点との間でρ={diag['raw_weighted_score_spearman']:.3f}と高いが、同じ36・56点を適用した結果のクラス構成は大きく変わった。順位が似ていることとラベルが同じことは別である。

## 3．学習・評価の具体的な条件

- LOPO：27名学習・1名評価を28回。評価者の6回答は全て学習から除外。
- 22/6：前回保存済みの無作為20,000分割をそのまま再使用。分割や乱数の引き直し、良い結果だけの選択はない。
- テキスト2特徴：文章難易度・専門語彙難易度。
- 音声3特徴：発声待ち時間・平均連続発話時間・内部発話割合。
- 音声1特徴：内部発話割合。他の2特徴だけを外し、同じ基準相対差・学習側質問中央値補正を使う。
- 欠損値は学習側中央値で補完、尺度変換は学習側RobustScaler。音声抽出は既存設定を固定し、再探索しない。
- LRはC=0.1、L2、max_iter=3000、クラス重みは学習側に存在するクラスを均等に重視するbalanced相当。
- 各回答の予測確率を上位2確率差（最低0.05）で重み付けし、1人の6回答で平均して最大クラスを最終判定。

単独の内部発話割合は補正後の値であり、「未補正の割合をそのまま入力した場合」と比較した結果ではない。新しく文字起こし・DB問い合わせ・LLM推論・強い雑音除去は行っていない。

## 4．学習側だけで配点を推定した追加検証

全28名で正答率を計算した採点表は、同じ28名の回答から基準を作っている。ラベルを固定した記述的な比較には使えるが、評価対象者が採点基準の推定に全く関わらない新規データ評価とは異なる。

そのため、各回の学習27名または22名だけで配点を計算し、その配点を学習者と評価者の両方へ適用した。この場合、被験者の同じ正誤でも分割により得点・ラベルが変わる。新しい固定ラベル表とは別の感度分析として扱う。

{table('weighted_train_only')}

LOPOの評価ラベルは低17・中9・高2名となり、全28名配点と2名のラベルが異なった。22/6では延べ120,000評価のうち{int(b.test_labels_different_from_global.sum()):,}件（{100*b.test_labels_different_from_global.sum()/120000:.1f}%）が全28名配点のラベルと異なった。配点推定に使う人が変わると、境界付近の分類も変わることが分かる。

## 5．高クラスが少ない影響

全28名配点の新ラベルでは、高はP010とP013の2名だけ。20,000分割中{int(support.folds_without_train_high):,}回（{100*support.folds_without_train_high/20000:.1f}%）は2名とも評価側に入り、学習側に高の例がなかった。これを避けるための分割の引き直しはしていない。

その分割では学習済みクラスだけでモデルを作り、高の確率は出力整形のため0にした。「高を適切に識別できた」という意味ではない。学習側だけで配点を推定する場合は、高のいない学習分割が{int(strict.folds_without_train_high):,}回になった。少数クラスの欠落は指標とともに明記する必要がある。

## 6．なぜ正解率だけで判断してはいけないか

再採点ラベルの統合3特徴LOPOは75.0%だが、クラス別では低19/19名、中1/7名、高1/2名。多数を占める低の正解が全体精度を支えている。Macro-F1は0.494であり、「全クラスを良く分類できた」とは言えない。

内部発話割合だけでは低15/19名、中0/7名、高0/2名だった。テキストを加えても中0/7名、高0/2名で、今回の補正・分類条件では、内部発話割合だけの採用を支持する結果ではなかった。

また、旧ラベルと新ラベルは正解課題が異なる。元ラベルの統合LOPO82.1%、新ラベル75.0%という差や、反復評価75.2%→73.4%を、モデル自体の性能変化だけで説明しない。

## 7．採点法としての限界

正答率が低い理由には、必要な知識が難しいだけでなく、設問・選択肢の曖昧さや、資料内容との不一致などもあり得る。正答率が低い問題を重くしただけで、理解度測定の妥当性が高まったとは証明できない。

問題23と問題9は、その問題を除いた総正答数との相関（修正項目合計相関）がそれぞれ約−0.062、−0.055だった。28名では不安定な記述値であり、この2問が不良と断定はしない。今回は問題を削除せず全25問を使ったが、配点の正式採用前には問題内容と識別力の確認が必要である。

今回の逆数配点は、平滑化正答率と配点を算出する明示的な一案である。正解率が上がる採点法や境界を後付けで選んだものではない。全28名は過去に特徴・VAD探索済みであり、20,000回の反復を独立した20,000人の評価とも扱わない。

## 8．元採点との比較表

{table('original')}

内部発話割合1特徴の比較にも、同じ補正・集約を使用した。過去の「平均連続発話時間1特徴・補正なし・特徴先平均」の7/8名とは、特徴も処理も異なるので比較を混同しない。

## 9．成果物・再現

- [新しい点数とラベルのExcel](再採点_一覧.xlsx)
- [全28名の再採点CSV](再採点_全28名.csv)、[問題別正答率・配点](問題別正答率と新配点.csv)
- [図1 配点](figures/図1_問題別の新配点.png)、[図2 ラベルの変化](figures/図2_正解ラベルの変化.png)
- [図3 新ラベルの28名LOPO混同行列](figures/図3_再採点28名LOPO_混同行列.png)
- [図4 採点方式と精度比較](figures/図4_採点方式と精度比較.png)、[図5 22/6延べ混同行列](figures/図5_22名学習6名評価_延べ混同行列.png)
- [全指標](metrics_final.csv)、[LOPO全員の予測](LOPO28_predictions_final.csv)、[反復被験者別](participant_metrics_final.csv)
- [最終仕様](protocol_final.json)、[学習検証](validation_training_ratio_final.json)

図はPNG300dpi・PDF・SVG。元資料は読み取り専用で再利用した。初めの「平均連続発話時間のみ」という暫定解釈で作った出力も経緯として残したが、主結果はユーザー回答に従い内部発話割合へ差し替えた`*_ratio_final.npz`から集計した。音声3特徴とテキストの結果はこの差し替えで変わっていない。

新規スクリプトはrun.py、resume_parallel.py、finalize_ratio_lopo.py、analyze.py、report.py、verify.py。既存rakuten-envのNumPy・pandas・SciPy・scikit-learn・openpyxl・Matplotlibを使用。新規インストール・DB接続・外部API送信なし。再現は新規出力先を用意し、run.pyの`--single-feature ratio`、analyze.py、report.py、verify.pyの順に実行する。既存出力へ再実行すると排他作成で停止するため、元の結果へ上書きしない。

反復の並列計算は12CPUで約55秒。これは学習・推定・保存の実測で、最初の中断した直列計算、追加集計・図表作成時間は含めない。既存特徴量を利用しており、新規音声の文字起こし時間でもない。
'''
    md_new('難易度重み付け再採点_検証報告.md',text)
    print('Report and five figures created.',flush=True)


if __name__=='__main__':main()
