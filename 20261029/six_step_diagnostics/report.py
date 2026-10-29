"""Generate exact-data presentation charts and Japanese diagnostic reports."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
OUT=Path(__file__).resolve().parent;FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def load(n):return pd.read_csv(OUT/(n+'.csv'))
def write(n,t):(OUT/n).write_text(t,encoding='utf-8')
def table(d):
    def cell(x):return (f'{x:.3f}' if isinstance(x,float) else str(x)).replace('|','／').replace('\n',' ')
    return '\n'.join(['|'+'|'.join(map(str,d.columns))+'|','|'+'|'.join(['---']*len(d.columns))+'|',*['|'+'|'.join(cell(x) for x in row)+'|' for row in d.itertuples(index=False,name=None)]])
def export(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=250,bbox_inches='tight',facecolor='white')
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig)
M=load('02_metrics');P=load('02_predictions');GRID=load('01_parameter_metrics');CH=load('03_participant_changes')
def pick(cond,ev,mode='fusion',df=M):return df[(df.condition==cond)&(df.evaluation==ev)&(df['mode']==mode)].iloc[0]
def charts():
    fig,ax=plt.subplots(figsize=(11.8,6));evs=['old20_LOPO','all28_LOPO','old20_to_new8'];x=np.arange(3)
    for j,(cond,mode,label,col) in enumerate([('winner','text','テキストのみ','#888888'),('default','fusion','従来VAD・テキスト＋音声','#65a6ce'),('winner','fusion','82.1%設定・テキスト＋音声','#cb684c')]):
        vals=[pick(cond,e,mode) for e in evs];bars=ax.bar(x+(j-1)*.25,[v.accuracy*100 for v in vals],.23,label=label,color=col)
        for bar,v in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1,f'{v.accuracy*100:.1f}%\n({v.correct}/{v.n})',ha='center',fontsize=11)
    ax.set_xticks(x,['旧20名LOPO\n19名で学習→1名を評価','全28名LOPO\n27名で学習→1名を評価','旧20名→追加8名\n旧群のみで学習→追加群を評価']);ax.set_ylim(0,110);ax.set_yticks(range(0,101,20));ax.set_ylabel('被験者単位の正解率（%）');ax.legend(loc='upper center',ncol=1,fontsize=11);ax.set_title('図1　学習対象を変えると、同じ音声設定でも結果が変わる',pad=15)
    fig.text(.5,.005,'統合は3音声＋2テキスト特徴、テキスト単独は2特徴。固定LRを使用。いずれも探索評価。',ha='center',fontsize=10);fig.tight_layout(rect=[0,.04,1,1]);export(fig,'図1_評価条件別の推定精度')
    fig,axs=plt.subplots(1,2,figsize=(12,5.5));z=GRID[(GRID.family=='neighborhood')&(GRID.evaluation=='all28_LOPO')&(GRID['mode']=='fusion')];counts=z.correct.value_counts().sort_index()
    bars=axs[0].bar(counts.index,counts.values,color=['#cb684c' if i==23 else '#65a6ce' for i in counts.index]);axs[0].bar_label(bars);axs[0].set_xticks(counts.index,[f'{i}/28\n{i/28*100:.1f}%' for i in counts.index],fontsize=9);axs[0].set_ylabel('設定数');axs[0].set_title('周辺243条件：82.1%は5条件（2.1%）');axs[0].set_ylim(0,80)
    vals=[pick('default','all28_LOPO').correct,21,23,23];labels=['従来設定','連続発話時間\nだけ再測定','連続発話時間＋\n発声待ち時間を再測定','3特徴すべて\n再測定']
    bars=axs[1].barh(np.arange(4),vals,color=['#888888','#65a6ce','#cb684c','#cb684c']);axs[1].set_yticks(np.arange(4),labels,fontsize=10);axs[1].invert_yaxis();axs[1].set_xlim(0,28);axs[1].bar_label(bars,labels=[f'{v}/28' for v in vals],padding=4);axs[1].set_xlabel('正解した被験者数');axs[1].set_title('測定変更を特徴ごとに切り分ける')
    fig.suptitle('図2　82.1%は特徴の組合せで得られたが、近傍設定では変動する');fig.tight_layout(rect=[0,0,1,.94]);export(fig,'図2_設定感度と特徴別効果')
    fig,ax=plt.subplots(figsize=(11,6));conds=['winner','floor_005','floor_020','first_half','second_half','no_baseline'];labels=['基準音声全体\n（82.1%設定）','安定化定数\n0.05倍','安定化定数\n0.20倍','基準音声\n前半のみ','基準音声\n後半のみ','基準音声\n補正なし'];x=np.arange(len(conds))
    for j,(ev,label,col) in enumerate([('all28_LOPO','全28名LOPO','#65a6ce'),('old20_to_new8','旧20名→追加8名','#cb684c')]):
        vals=[pick(c,ev) for c in conds];bars=ax.bar(x+(j-.5)*.36,[v.accuracy*100 for v in vals],.34,label=label,color=col)
        ax.bar_label(bars,labels=[f'{v.correct}/{v.n}' for v in vals],padding=3)
    ax.set_xticks(x,labels,fontsize=11);ax.set_ylim(0,100);ax.set_ylabel('被験者単位の正解率（%）');ax.legend();ax.set_title('図3　基準音声の使い方により推定結果が変化する');fig.tight_layout();export(fig,'図3_基準音声補正の感度')
    pt=load('04_participant_descriptives');fig,axs=plt.subplots(1,2,figsize=(11,5.5));features=['continuous_speech_mean_seconds','relative_continuous_speech_mean_seconds']
    for ax,f,title in zip(axs,features,['補正前：連続発話時間（秒）','補正後：基準音声に対する相対差']):
        for cohort,label,col,mark in [('old20','旧20名','#65a6ce','o'),('new8','追加8名','#cb684c','^')]:
            g=pt[pt.cohort==cohort];ax.scatter(g[f],g.score,s=55,label=label,c=col,marker=mark,edgecolors='white',linewidth=.5)
        ax.set_xlabel(title);ax.set_ylabel('ペーパーテスト得点');ax.legend();ax.set_title('各被験者6回答の平均')
    fig.suptitle('図4　追加8名の得点との関連は、基準音声補正で変わる');fig.text(.5,.01,'追加8名のSpearman相関：補正前 0.932 → 補正後 0.038。探索的な関連であり、因果関係ではない。',ha='center',fontsize=10);fig.tight_layout(rect=[0,.05,1,.94]);export(fig,'図4_連続発話時間と得点の関係')
    MM=load('05_metrics');fig,ax=plt.subplots(figsize=(11,5.8));conds=['text','winner','ensemble_early','equal_late','stability_gate'];labs=['テキストのみ','特徴量統合\n82.1%設定','7設定の\n統合予測を平均','確率融合\n50：50','測定安定性で\n音声比率を調整'];x=np.arange(len(conds))
    for j,(ev,label,col) in enumerate([('all28_LOPO','全28名LOPO','#65a6ce'),('old20_to_new8','旧20名→追加8名','#cb684c')]):
        vs=[pick('winner',ev,'text') if c=='text' else pick('winner',ev) if c=='winner' else pick(c,ev,df=MM) for c in conds]
        bars=ax.bar(x+(j-.5)*.36,[v.accuracy*100 for v in vs],.34,label=label,color=col);ax.bar_label(bars,labels=[f'{v.correct}/{v.n}' for v in vs],padding=3)
    ax.set_xticks(x,labs);ax.set_ylim(0,100);ax.set_ylabel('被験者単位の正解率（%）');ax.legend();ax.set_title('図5　安定性を利用しても、追加8名ではテキスト単独を超えなかった');fig.tight_layout();export(fig,'図5_測定安定性を利用した融合')
    fig,axs=plt.subplots(2,3,figsize=(11,7.8))
    for i,ev in enumerate(['all28_LOPO','old20_to_new8']):
        for j,(mode,title) in enumerate([('text','テキストのみ'),('audio','音声のみ'),('fusion','テキスト＋音声')]):
            ax=axs[i,j];v=pick('winner',ev,mode);cm=np.array(json.loads(v.cm));ax.imshow(cm,cmap='Blues',vmin=0,vmax=12)
            for (a,b),n in np.ndenumerate(cm):ax.text(b,a,str(n),ha='center',va='center',fontsize=18,color='white' if n>=7 else '#222')
            ax.set_xticks(range(3),['低','中','高']);ax.set_yticks(range(3),['低','中','高']);ax.set_xlabel('推定');ax.set_ylabel('正解ラベル');ax.set_title(f'{title}：{v.correct}/{v.n}',fontsize=13)
        axs[i,0].text(-.75,.5,'全28名LOPO' if i==0 else '旧20名→追加8名',transform=axs[i,0].transAxes,rotation=90,ha='center',va='center',fontsize=13)
    fig.suptitle('図6　追加8名の「中」は、音声追加後も正解できていない');fig.text(.5,.01,'追加8名の正解ラベルには「高」がない。音声は82.1%設定。いずれも被験者単位。',ha='center',fontsize=10);fig.tight_layout(rect=[.03,.04,1,.95]);export(fig,'図6_三手法の混同行列')
    data=[]
    for pid in sorted(P[P.cohort=='new8'].participant_id.unique()):
        z=P[(P.condition=='winner')&(P.participant_id==pid)];old=z[z.evaluation=='old20_to_new8'].set_index('mode');mix=z[(z.evaluation=='all28_LOPO')&(z['mode']=='fusion')].iloc[0]
        data.append([pid,old.iloc[0].truth,old.loc['text','predicted'],old.loc['audio','predicted'],old.loc['fusion','predicted'],mix.predicted])
    fig,ax=plt.subplots(figsize=(11,5.8));ax.axis('off');t=ax.table(cellText=data,colLabels=['被験者','正解','テキスト','音声','統合\n旧20名で学習','統合\n他の27名で学習'],cellLoc='center',loc='center');t.auto_set_font_size(False);t.set_fontsize(13);t.scale(1,2.0)
    for j in range(6):t[0,j].set_height(t[0,j].get_height()*1.65);t[0,j].set_facecolor('#eeeeee')
    for i,row in enumerate(data,1):
        for j in range(2,6):t[i,j].set_facecolor('#e3f1e8' if row[j]==row[1] else '#fbe5e1')
    ax.set_title('表1　追加8名の予測：学習データの違いで2名が改善',pad=18);fig.text(.5,.015,'緑：正解／赤：誤分類。テキスト・音声も旧20名で学習。\n右端は評価対象者を除外し、追加群の他7名を学習に含める。',ha='center',fontsize=10);fig.tight_layout(rect=[0,.08,1,1]);export(fig,'表1_追加8名の予測と学習条件')
def reports():
    near=GRID[(GRID.family=='neighborhood')&(GRID.evaluation=='all28_LOPO')&(GRID['mode']=='fusion')]
    baseline= M[(M['mode']=='fusion')&M.evaluation.isin(['all28_LOPO','old20_to_new8'])].pivot(index='condition',columns='evaluation',values='correct').reset_index()
    swap=load('02_feature_swap_metrics');swap=swap[(swap['mode']=='fusion')&swap.evaluation.isin(['all28_LOPO','old20_to_new8'])].pivot(index='condition',columns='evaluation',values='correct').reset_index()
    write('01_設定組合せと近傍検証.md',f'''# 1．82.1%を作った設定と近傍安定性

## 実施したこと

従来と最高候補の各パラメーターを二択にして2^5=32条件を全比較した。さらに候補周辺3^5=243条件を固定して比較。全275条件が成立し、回答や被験者を削除していない。分類器・ラベル・特徴数・学習分割は同一。今回の設定選択は探索であり、正式な未知データ評価ではない。

|項目|従来|82.1%設定|周辺検証の3水準|
|---|---:|---:|---|
|分位点間の閾値位置 alpha|0.35|0.425|0.40 / 0.425 / 0.45|
|ピークからの許容幅 cap（dB）|30|25|22.5 / 25 / 27.5|
|閾値への加算 shift（dB）|0|1|0.75 / 1 / 1.25|
|短い間を結合する基準（秒）|0.15|0.20|0.18 / 0.20 / 0.22|
|短い活動を除去する基準（秒）|0.10|0.08|0.07 / 0.08 / 0.09|

閾値=max(p10+alpha×(p90−p10),最大RMS dB−cap)+shift。数値は正規化波形のRMSに対する相対dBで、校正された音圧ではない。10 ms単位、基準未満の区間を処理する。短い活動を除去してから短い無音を結合する。息・声・雑音を識別する学習済みVADではない。

## 結果

- 32条件の全28名統合では従来19/28→全変更23/28。単独変更ではalpha 18/28、cap 19/28、shift 18/28、間の結合19/28、短音除去16/28。単独の改善を積み上げた結果ではなく、組合せ依存。
- 周辺243条件：最小17/28（60.7%）、中央値20/28（71.4%）、最大23/28（82.1%）。23正解は5/243条件（2.1%）。以前の有限探索では最高が1条件だったが、今回の別の近傍集合では5条件となった。最高値は同じでも、唯一の設定とは言えない。
- 旧20→追加8名では周辺条件の範囲3～5/8、中央値4/8。全28名向けの設定調整が追加群への転移を自動的に改善しない。
- 特徴ごとに回答・基準音声の両方を再測定した値へ置換すると下表となった。

{table(swap)}

featuresの3桁は「発声待ち時間・連続発話時間・内部発話割合」の順。1=候補設定による測定、0=従来測定。モデルへ入れる特徴は常に3つ。連続発話時間だけの更新で19→21名、さらに発声待ち時間を更新すると23名。内部発話割合の測定更新は全28名の正解人数を追加改善しなかった。ただし、この特徴が不要という意味ではない（削除検証では23→22名）。

## 解釈

測定値・基準との差・学習した分類境界が組合せで変化したことが、4名の改善に寄与した。心理的な理解が正しく測れた証明ではない。精度を基準に選んだVADが実発声の検出精度も高いとは限らない。既存の8回答概数監査でも候補設定による開始時刻誤差の改善は示されていない。

出力：01_parameter_metrics.csv、01_factor_effects.csv、02_feature_swap_predictions.csv。図2を参照。
''')
    write('02_基準音声補正の検証.md',f'''# 2．基準音声補正の検証

## 方法

原音を16 kHzモノラル化し、基準音声全体、時間で二等分した前半・後半から同一設定で特徴を抽出した。28名全員で活動を検出できた。半分の開始時刻は各切り出し区間を0秒とするため、半分の発声待ち時間は元音声の開始待ちと同じ意味ではない。これを切り分けるため、内部2特徴だけを半分から採り、発声待ち時間は全体から残す条件も設けた。

補正は (回答−基準)/(基準の絶対値＋安定化定数)。安定化定数は学習側の基準値絶対値の中央値×0.1、最小0.001。0.05倍・0.20倍も比較。質問別中央値補正、欠損補完、尺度変換は学習側だけで計算した。記述統計用の相対値のみ全28名の定数を使い、推定には使っていない。

## 結果（正解人数）

{table(baseline)}

- 全体の基準音声で23/28、前半のみ19/28、後半のみ14/28。後半でも開始待ちだけ全体値を残すと17/28。区間の選び方と、切り出し起点の両方に感度がある。
- 補正なし15/28、単純差21/28。補正には現データで利点がある一方、基準音声はどの部分でも交換可能ではない。
- 安定化係数0.05/0.20ではどちらも22/28。極端なゼロ除算だけが23/28を作ったとは考えにくいが、1名分の変動はある。
- 回答だけを新設定・基準を従来設定にすると18/28、逆も18/28。両方を同一設定で処理する必要性が示唆される。ただし同一設定なら必ず正しい発声検出という意味ではない。
- 追加8名では連続発話時間と得点の相関が補正前0.932、補正後0.038。旧20名では0.720→0.755。追加群の基準音声補正が得点との関連を弱めた可能性がある。ただし追加8名の結果を見た探索的関連であり、補正が真の知識情報を消したとは断定できない。
- 確認として3特徴それぞれの補正あり／なし全8組合せも比較。旧20→追加8名の統合は最大4/8で、特定の補正を外すだけでは改善しなかった。単一特徴の相関の改善は分類性能の改善を保証しない。

## 限界

前半・後半で話題や発話の状態が変わる影響と、音響測定誤差は未分離。基準録音の内容・長さを標準化する必要がある。発声待ちの基準差は、同じ課題・同じ開始合図でない限り特に慎重に扱う。

出力：02_baseline_segment_features.csv、02_metrics.csv、supp_selective_baseline_metrics.csv。図3・図4。
''')
    agg=load('03_aggregation_metrics');agg=agg[(agg['mode']=='fusion')&agg.condition.str.startswith('winner')&agg.evaluation.isin(['all28_LOPO','old20_to_new8'])].pivot(index='condition',columns='evaluation',values='correct').reset_index()
    write('03_回答依存と集約の検証.md',f'''# 3．1回答への依存と集約

## 方法

被験者を除外して学習した同じモデルの回答別確率を保存し、集約だけを変更した。6回答の単純平均・中央値・既存加重平均・重み上限付き平均を比較。加重平均の重みは最大確率−第2確率（最低0.05）、上限付きは最大0.20。確率は正答率に校正済みではない。q1～q6を1問ずつ除く検証は再学習ではなく、推定後の集約から当該回答を除いた感度分析。

## 結果（正解人数）

{table(agg)}

加重平均23/28、単純平均22/28、中央値19/28、上限付き23/28。加重平均は候補条件の性能に寄与したが、最大確信度を際限なく強く反映する必要はなかった。

1問を除くと全体は21～23/28。特定の1問だけで全体性能が成立しているわけではない。一方、P027は高と中の最終確率差が0.00419で、6通りの除外のうち2通りで判定が変わる。4名の改善がすべて頑健とは言えない。最大の回答重みは58.2%、被験者別中央値31.2%。1問が半分を超える例があり、確率校正や上限付き集約は点検候補。

追加8名では中央値5/8、加重平均4/8。ただし全28名では中央値で4名分低下。追加群だけに都合のよい集約を選ぶべきではない。

候補統合の追加8名では、被験者単位の最大予測確率の平均が正解者0.507、誤分類者0.520で、誤分類者の方がわずかに高かった。確信度が高ければ正しいとは言えない。Brierスコア・対数損失・5区間ECEをsupp_probability_calibration.csvへ保存した。8名での校正指標は不安定であり、今回は校正器を追加学習せず診断にとどめた。

回答別の正解ラベルを新設したものではなく、全体の参加者ラベルとの関係を診断している。各回答の内容正誤を示す結果ではない。

出力：03_aggregation_metrics.csv、03_participant_changes.csv、02_answer_probabilities.csv。
''')
    write('04_追加8名で失敗する条件.md','''# 4．追加8名に適用したときの失敗要因

## 比較条件の違い

全28名LOPOの82.1%は27名で学習して1名を予測する。その追加群部分は6/8（75%）。一方、旧20名のみで学習すると追加群は4/8（50%）。追加群の他7名を学習に含めるかどうかが異なる。評価本人はどちらも学習に含まれていない。

同じ追加群のP012（低）は「高→低」、P022（中）は「高→中」に変化した。すなわち追加群の特徴を持つ学習例が加わると2名を正しく分類できた。これは学習集団への依存を直接示す。両群に本質的な人間の違いがあることや、追加群の録音が悪いことを証明するものではない。

## 従来設定から何が変化したか

旧20→追加8名ではP007（低）が高→低に改善した一方、P012（低）が低→高に悪化。人数は4/8のまま。候補設定でも中3名は全員不正解（P002・P022を高、P025を低）。テキスト単独ではP012とP025は正解しており、統合で2名分悪化した。音声単独は3/8、統合4/8で、テキスト単独6/8に及ばない。

## 群・設問・回答時間

旧群は低7・中6・高7、追加群は低5・中3・高0。追加群から高クラスへの識別性能は評価できない。仮に全員低と予測するだけで5/8となるため、50%という結果を単独で有効と評価できない。

各人6回答の平均を取り、その群内中央値で比較すると録音時間は旧26.18秒・追加14.27秒、明示的無回答の割合は旧16.7%・追加33.3%。内部発話割合の相対差は旧−0.124・追加＋0.110。得点範囲28～52点の旧8名と比較しても、相対差は旧−0.164・追加＋0.110だった。短い回答で内部発話割合が高くなるなど、同じ音声特徴の意味が内容や長さによって変わる可能性がある。

ただし比較44項目の多重検定補正後にq<0.05の差はなかった。得点範囲を合わせても点数分布・ラベル構成は完全には一致していない。個々の群差を確定した原因とは断定しない。

## 重要な補助結果

候補設定の内部発話割合を分類器から除くと追加8名は4→5名に改善するが、中3名は依然0名正解。全28名は23→22名。発声待ちを除くと全28名18/28、連続発話時間を除いても18/28。旧群で有効な特徴が追加群で同じ役割を果たすとは限らない。

各設問・回答時間・無回答割合の記述統計を04_question_descriptives.csvに保存した。正解を見て特定の回答を除外する操作はしていない。

図1、図4、図6、表1を参照。今回の結果は学習集団・補正・ラベル構成への依存を示すが、思考・想起・説明構成という心理的原因は確定できない。
''')
    mm=load('05_metrics');mm=mm[mm.evaluation.isin(['all28_LOPO','old20_to_new8'])].pivot(index=['condition','mode'],columns='evaluation',values='correct').reset_index()
    write('05_測定安定性による融合.md',f'''# 5．測定の不安定さを利用した融合

## 方法

中心設定と、最小活動長0.06/0.10秒、間の結合0.18/0.22秒、閾値加算0.75/1.25 dBを1項目ずつ変えた計7設定を利用。いずれも同種のエネルギーVADであり、異なるVADモデルの比較ではない。

各分割の学習側のみで7つの分類器を学習し、同じ評価回答に対する予測の一致率を算出。正解ラベルを用いず、中心設定と同じクラスになる割合aから、音声比率w=0.5×max(0,(a−1/3)/(2/3))を決めた。音声の最大比率は0.5、残りはテキスト。7設定の予測確率を平均する方法も比較。式は診断用の固定仮説であり、最適な重みや校正済み確信度ではない。

## 結果（正解人数）

{table(mm)}

中心設定の統合23/28・4/8に対して、7設定の統合確率を平均すると22/28・5/8。安定性ゲートは20/28・5/8。追加群では1名分改善したが、テキスト単独6/8を超えず、中3名も全員不正解。音声側だけの7設定平均は追加群3/8で改善しなかった。

## 解釈

測定設定による揺れを抑える効果は限定的。安定した予測でも、知識を表さない特徴に依存すれば安定して誤る。測定不安定性だけでなく、群ごとの特徴とラベルの関係も問題である。ただし、この一つのゲートが失敗しただけで、すべての統合方法が無効とは言えない。

出力：05_reliability.csv、05_ensemble_members.csv、05_metrics.csv。図5。
''')
    bm=load('06_boundary_metrics');bm=bm[(bm['mode']=='fusion')&bm.evaluation.isin(['all28_LOPO','old20_to_new8'])].pivot(index='condition',columns='evaluation',values='correct').reset_index()
    write('06_ラベル境界とテスト設問統計.md',f'''# 6．ラベル境界とテスト設問の点検

## 方法

主分析は既存score.csvのクラスターを変更せず使用。得点<36を低、36以上56未満を中、56以上を高とする区切りが既存全28名のラベルを再現することを確認した。これは既存クラスターの元の生成方法を再現したという意味ではない。

感度分析では低中境界32/36/40点、中高境界52/56/60点の9通りで再学習・評価。変更幅4点は25問中1問分。候補音声設定とモデルは固定。境界ごとに正解自体が変わるため、異なる境界の正解率を直接比べて「モデルが改善した」とは言わない。点数CSV・クラスターは書き換えていない。

## 結果（正解人数）

{table(bm)}

実質的にラベルが変わらない境界同士では同結果。実際にラベルが変わる設定では全28名が16～23/28、追加8名が0～4/8となった。分類境界に依存し、音声検出設定を直すだけでは解消しない。0/8は新しい境界に対する結果で、現行ラベルで0/8になったという意味ではない。

## ペーパーテスト

正式指定の「★考慮無し」25問を用いた。二値項目の内部一貫性係数（Cronbachのα、同一標本分散規約のKR-20相当）は旧20名0.838、全28名0.786、追加8名−0.200。追加8名は少数かつ得点範囲が狭いため不安定であり、負値だけでテストが不適切と結論しない。個別の設問正解と、その設問を除く総得点の相関は、全28名で第9問−0.055、第23問−0.062。設問数や対象数が少なく、小さい負相関を理由に問題を削除しない。

記録差：P027はscore.csvで60点、正式Excelでは56点。現行36/56境界なら両方高で、主分析のクラスに影響なし。ただし60点境界では判定が分かれる。この感度分析は既存score.csv基準で統一した。採点元の確認が必要であり、原ファイルを自動修正していない。

出力：06_item_statistics.csv、06_boundary_labels.csv、06_score_discrepancies.json、supp_score_discrepancy_boundary_effect.csv。
''')
    write('研究進捗報告_総括.md','''# 82.1%の成立要因と追加8名への適用：6段階の探索的検証

実施フォルダ：20261029/six_step_diagnostics。原音196件（回答168＋基準28）、被験者28名。既存コード・原音・採点・モデルは変更せず、外部サービスへ送信していない。

## 結論

**82.1%は再現した。ただし、音声を正確に測れるようになったから一律に改善した、という結果ではなかった。** 測定設定、基準音声との差、分類器の学習集団、回答集約が組み合わさり、全28名LOPOで4名が改善した。旧20名だけで学習して追加8名を推定すると、同じ変更で改善1名・悪化1名となり4/8名のままだった。

追加8名が「悪いデータ」と判明したわけではない。全28名LOPOでは追加群の他7名も学習に入り、追加群部分は6/8名。一方、旧20名のみで学習すると4/8名。この差から、学習集団への依存があることを確認した。

## 研究報告に使う主要結果

|検証|全28名LOPO|旧20名で学習→追加8名|
|---|---:|---:|
|テキストのみ|14/28（50.0%）|6/8（75.0%）|
|従来VAD・テキスト＋音声|19/28（67.9%）|4/8（50.0%）|
|82.1%設定・テキスト＋音声|23/28（82.1%）|4/8（50.0%）|
|7設定の統合予測を平均|22/28（78.6%）|5/8（62.5%）|
|測定安定性で音声比率を調整|20/28（71.4%）|5/8（62.5%）|

ここでのテキストのみは、固定された文章難易度・専門語彙難易度を同じLRで学習する比較。過去の別のラベル判定規則の結果と混在させない。

### 1．なぜ82.1%になったのか

- **測定変更の組合せが寄与した。** 5設定の従来／候補を全32組合せで確認。単独変更では最大でも従来と同じ19/28だったが、全変更では23/28となった。
- **測定更新の主な寄与は連続発話時間と発声待ち時間。** 連続発話時間だけを新設定で測定すると21/28、発声待ち時間も新設定にすると23/28。内部発話割合の測定更新は追加の人数改善なし。ただし特徴自体の削除は23→22名で、不要とまでは言えない。
- **改善したのはP007（低）、P022（中）、P027（高）、P028（高）。** 全28名では悪化0名。P027は高と中の確率差0.00419で、1問の除外により判定が変わるため、4名すべてが安定して改善したとは言えない。
- **基準音声の同時再測定と集約も関与。** 回答だけ、基準だけを新設定にすると各18/28。両方変更すると23/28。6回答の単純平均は22/28、加重平均は23/28。
- **最高値は近傍で安定していない。** 周辺243条件の中央値71.4%、範囲60.7～82.1%。82.1%は5条件（2.1%）。「どの近い設定でも82%」ではない。

### 2．なぜ追加8名には同じように通用しないのか

- **学習集団が違う。** 82.1%の評価では追加群に似た例も学習に入る。旧20名だけで学習したときとは分類境界が異なり、P012・P022の正誤が変わった。
- **改善と悪化が相殺。** 追加群ではP007が改善し、P012が悪化。旧群で高判定と結び付いた音声特徴が、追加群の低・中にも現れうる。
- **補正後の特徴と得点の関係が異なる。** 追加群の連続発話時間と得点は補正前の相関0.932に対し補正後0.038。ただし補正を外すだけでは分類は改善しなかった。相関の高さと、他の特徴を含めた分類の有効性は別問題。
- **中理解度が残る。** 候補の統合では追加群の中3名が全員誤分類。安定性ゲートや7設定平均でも中3名は正解できなかった。
- **ラベル・回答分布が偏る。** 追加群には高がなく、回答が短く無回答が多い傾向がある。ただし群差は多重検定補正後には有意でなく、原因の確定ではない。

### 3．改善案を試した結果

7設定平均・安定性ゲートで追加群は4→5/8に改善したが、テキスト単独6/8を超えなかった。全28名では23/28より低下した。したがって、今回のデータだけで万人に有効な統合方法が確立したとは言えない。新しい最良モデルに自動置換せず、診断結果として保存した。

## 言えることと言えないこと

|位置付け|内容|
|---|---|
|実験で確認したこと|設定の組合せ・基準音声区間・学習集団・回答集約により予測が変わる|
|可能性として示されたこと|補正が追加群の有用な情報を弱める、短い回答の特徴が旧群の高理解度と似る|
|まだ言えないこと|息・雑音を正しく排除したから改善した、音声が真の知識を直接測った、追加群のデータ品質が悪い|
|今回確定していないこと|未知被験者への安定した改善、心理的な遅延原因、全手法・連続パラメーター空間の最適性|

全28名の従来→候補の改善4・悪化0に対する対応検定p=0.125。被験者再標本化の探索的95%差区間は＋3.6～＋28.6ポイントだが、最良設定の事後選択を含むため、これを独立した改善の証拠とはしない。追加8名もすでに探索で使用したので、今後の独立な確認用データとは呼ばない。

## 次にすること

1. 追加群の中3名を重点に、正解基準と回答内容の対応を点検する。モデルの誤分類を理由にラベルを書き換えない。
2. 基準音声の内容・長さ・開始合図を統一し、発声待ちを相対補正する意味を再確認する。基準音声後半の使用は別の開始待ちを作るため注意する。
3. 新規データでは、テキスト単独と固定した音声統合候補を同じ条件で比較する。測定を正解ラベルなしで決め、結果を見て設定を変えない。
4. P027の点数記録差（CSV60点／正式Excel56点）を確認する。現行ラベルはどちらも高で主結果には影響しないが、境界変更には影響する。

## 図表の選び方

発表の中心は**図1（評価条件の違い）・図2（82.1%の成立と不安定性）・表1（追加群の失敗）**。補正を議論する場合は図3・図4、改善案の結果には図5、低中高の内訳には図6を使う。すべてPNGとPDFを出力。PDFは拡大しても文字が粗くならない。

## 再実行

```bash
./rakuten-env/bin/python 20261029/six_step_diagnostics/analyze.py
./rakuten-env/bin/python 20261029/six_step_diagnostics/supplement.py
./rakuten-env/bin/python 20261029/six_step_diagnostics/report.py
```

必要ライブラリ：numpy、pandas、scipy、scikit-learn、librosa、openpyxl、matplotlib。既存rakuten-envを使用し、追加インストールなし。既存のモデル・抽出・採点読込関数を再利用。グリッド結果は新フォルダのJSONへ保存し、同じ条件は再利用する。コード・入力を変更した再実験は別出力フォルダを使う。原音196件のハッシュ一致も確認した。個人名は報告に出さずP番号を使用。
''')
    write('発表用_説明文.md','''# 進捗報告での説明例

## 現在の問題

音声とテキストを組み合わせると、28名のLOPOでは82.1%まで向上しました。しかし、旧20名だけで学習して追加8名を推定すると50%となり、テキストのみの75%を下回りました。何が最高精度を作り、なぜ追加群へそのまま適用できないかが問題でした。

## 行ったこと

音声検出設定の全32組合せと最高設定周辺243条件を調べました。さらに基準音声の前半・後半、各音声特徴の追加効果、1回答を除いた場合の変化、群ごとの特徴分布を比較しました。測定が不安定な回答では音声の影響を弱める方法と、ラベル境界・ペーパーテストの設問統計も検証しました。

## 結果と考察

図2のように、連続発話時間と発声待ち時間の測定変更が組み合わさることで、全28名では19名から23名へ改善しました。ただし、周辺243条件の正解率中央値は71.4%で、最高値が広い設定範囲で保たれたわけではありません。

図1・表1に示す通り、追加群の他の被験者を学習に含める場合と、旧20名だけで学習する場合では、追加群2名の判定が変わりました。また、最高設定への変更は追加8名では改善1名・悪化1名で、正解数が増えませんでした。つまり、音声特徴の使い方が学習集団に依存していると考えられます。

図5の安定性を利用した方法では追加8名の正解が4名から5名になりましたが、テキスト単独の6名を超えませんでした。特に中理解度3名は改善しておらず、音声の測定誤差だけでなく、特徴と正解基準の対応も検討する必要があります。

## 今後の予定と議論したい点

基準音声の取り方と、音声が補うべき理解度の側面を整理します。中理解度の正解基準と実際の説明内容が一致しているかも点検します。その上で条件を固定し、結果をまだ見ていない新しい被験者で、テキスト単独を上回れるか確認します。最高値だけを優先するのか、設定や被験者が変わっても結果が保たれる方法を優先するのかを議論したいです。
''')
if __name__=='__main__':charts();reports();print('7 figures (PNG+PDF), six reports, synthesis and presentation text created')
