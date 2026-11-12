from run import *
os.environ['MPLCONFIGDIR']=str(HERE/'runtime_cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':12,'pdf.fonttype':42,'svg.fonttype':'none'})


def main():
    split=pd.read_csv(HERE/'split.csv');m=pd.read_csv(HERE/'metrics.csv');p=pd.read_csv(HERE/'predictions.csv');timing=json.loads((HERE/'timing.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(11.8,4.8))
    for ax,r,label in zip(axes,m.itertuples(),['テキストのみ','音声のみ','テキスト＋音声']):
        cm=np.array(json.loads(r.cm));ax.imshow(cm,cmap='Blues',vmin=0,vmax=3)
        for i in range(3):
            for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=22,color='white' if cm[i,j]>1.5 else 'black')
        ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS);ax.set_xlabel('予測');ax.set_ylabel('正解')
        ax.set_title(label+f'\n{r.correct}/6名（{100*r.accuracy:.1f}%）')
    fig.suptitle('28名から無作為に22名学習・6名評価：1回の固定分割',fontsize=15)
    fig.text(.5,.015,'seed=2026111201。行＝正式筆記得点由来の正解、列＝予測。低2・中1・高3名。\n同じ28名は過去に探索済み。今回の100%は将来性能の保証ではない。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.13,1,.90),w_pad=2)
    for ext in ['png','pdf','svg']:fig.savefig(new_path('混同行列_22名学習6名評価.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)
    lines=[]
    for pid,z in p.groupby('participant_id'):
        z=z.set_index('family');lines.append('|'+pid+'|'+str(int(z.official_score.iloc[0]))+'|'+z.truth.iloc[0]+'|'+'|'.join(z.loc[f,'predicted'] for f in FAMILIES)+'|')
    train=split[split.role=='train'];test=split[split.role=='test']
    text='''# 無作為22名学習・6名評価：1回の結果

## 目的・方法

28名から無作為に22名を学習、6名を評価に分けたときの被験者単位の成績を確認した。NumPyのdefault_rng(seed=2026111201).permutation(28)の先頭22名を学習、残り6名を評価とし、クラスの層化や分割の引き直しは行っていない。同じ人の6回答は全て同じ側へ入れた。LOPOではなく、1回だけのホールドアウト評価である。

既存の音声検出設定・特徴を固定し、テキスト2特徴、音声3特徴、統合5特徴を比較した。L2正則化付き多クラスロジスティック回帰C=.1、元3クラスを均等に重視する重み、基準音声に対する安定化相対差、学習側質問別中央値補正、学習側中央値補完とRobustScalerを再利用。欠損補完・尺度化・補正の統計量は22名のみ。6回答の確率は上位2確率差（下限.05）で加重平均。評価6名のラベルを条件調整には使っていない。

学習22名（132回答）：'''+ '、'.join(train.participant_id)+'''

評価6名（36回答）：'''+ '、'.join(test.participant_id)+'''

## 結果

|方法|正解人数|Accuracy|Macro-F1|
|---|---:|---:|---:|
'''+ '\n'.join(f'|{dict(text="テキスト",audio="音声",fusion="統合")[r.family]}|{r.correct}/6|{100*r.accuracy:.1f}%|{r.macro_f1:.3f}|' for r in m.itertuples())+'''

|被験者|得点|正解|テキスト|音声|統合|
|---|---:|---|---|---|---|
'''+ '\n'.join(lines)+f'''

評価群は低2・中1・高3名。音声・統合では全員正解し、テキストで高→低へ誤ったP028が正解に変わった。今回の固定予測では改善1名、悪化0名だが、評価は6名だけである。例えば統合のP018は低.527・中.380であり、全ての判定が圧倒的な確率差だったわけではない。

## 時間

既存の特徴量を利用する分析本体は{timing['analysis_seconds']:.3f}秒、依存モジュールの読み込み込みで{timing['total_compute_including_import_seconds']:.3f}秒だった。3モデルの学習・推定は各約0.006秒。元データのハッシュ照合・図表生成・報告作成はこの本体時間に含めていない。新規の文字起こしや音声特徴抽出も行っていない。処理の開始から最終確認までの作業時間と、モデル計算時間は異なる。

## 解釈・注意

この分割では音声の追加が1名の修正に寄与したが、無作為分割1回で最高性能や安定性は判断しない。学習群に追加群の他7名が入り、評価群の追加参加者は1名だけである。旧20名だけで追加8名を判定する外部群比較とは学習集団と評価構成が異なる。

さらに既存VAD・特徴候補は同じ28名の過去結果から探索済みなので、今回の22/6分離をしただけで独立未使用データの評価に戻るわけではない。100%を未知参加者への性能として保証しない。分割反復をする場合は回数・乱数列を事前に固定し、最良の1回だけでなく分布を示す。

[混同行列](混同行列_22名学習6名評価.png)、[分割一覧](split.csv)、[全予測確率](predictions.csv)、[実測時間](timing.json)、[検証](validation.json)。元データ・正式ラベル・過去結果の変更はなし。実行はプロジェクト直下から`./rakuten-env/bin/python -B 20261112/random_holdout22_6/run.py`。同出力へ再実行すると上書き防止で停止するため、新規出力先を用意する。
'''
    md_new('22名学習6名評価_検証報告.md',text)
    assert len(p)==18 and p.groupby('family').participant_id.nunique().eq(6).all()
    print('Report and confusion matrices created.')


if __name__=='__main__':main()
