"""Participant-level descriptive plots from verified 82.1%-setting features."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
from scipy.stats import spearmanr

OUT=Path(__file__).resolve().parent;SRC=OUT.parent/'six_step_diagnostics'
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':12,'pdf.fonttype':42})
FEATURES=[('response_onset_latency_seconds','発声待ち時間','秒'),('continuous_speech_mean_seconds','連続発話時間','秒'),('internal_speech_ratio','内部発話割合','%')]
COLORS=['#347caf','#d76b43']
def savefig(fig,name):
    for ext in ['png','pdf']:fig.savefig(OUT/(name+'.'+ext),dpi=240,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def table(d):
    return '\n'.join(['|'+'|'.join(d.columns)+'|','|'+'|'.join(['---']*len(d.columns))+'|',*['|'+'|'.join(map(str,row))+'|' for row in d.itertuples(index=False,name=None)]])
def main():
    d=pd.read_csv(SRC/'04_participant_descriptives.csv');assert d.participant_id.nunique()==28
    stats=[];corr=[]
    for prefix,kind in [('', '補正前'),('relative_','基準音声補正後')]:
        for f,name,unit in FEATURES:
            for cohort in ['old20','new8']:
                z=d[d.cohort==cohort];x=z[prefix+f];rho,p=spearmanr(x,z.score)
                stats.append(dict(kind=kind,feature=name,cohort=cohort,n=len(z),median=x.median(),q25=x.quantile(.25),q75=x.quantile(.75),minimum=x.min(),maximum=x.max()))
                corr.append(dict(kind=kind,feature=name,cohort=cohort,n=len(z),rho=rho,p_unadjusted=p))
    pd.DataFrame(stats).to_csv(OUT/'群別分布統計.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(corr).to_csv(OUT/'得点との相関.csv',index=False,encoding='utf-8-sig')
    d.to_csv(OUT/'被験者別特徴量_28名.csv',index=False,encoding='utf-8-sig')
    fig,axs=plt.subplots(2,3,figsize=(13,8.4));rng=np.random.default_rng(20261029)
    for row,prefix in enumerate(['','relative_']):
        for col,(f,name,unit) in enumerate(FEATURES):
            ax=axs[row,col];scale=100 if not prefix and unit=='%' else 1
            data=[d.loc[d.cohort==c,prefix+f].to_numpy()*scale for c in ['old20','new8']]
            bp=ax.boxplot(data,positions=[0,1],widths=.42,patch_artist=True,showfliers=False)
            for patch,color in zip(bp['boxes'],COLORS):patch.set_facecolor(color);patch.set_alpha(.18)
            for k,(x,color) in enumerate(zip(data,COLORS)):
                ax.scatter(k+rng.uniform(-.12,.12,len(x)),x,s=32,color=color,alpha=.85)
            if prefix:ax.axhline(0,color='#888',linestyle=':',linewidth=1)
            ax.set_xticks([0,1],['旧20名','新8名']);ax.set_ylabel('基準音声に対する相対差' if prefix else unit);ax.set_title(name+('：補正後' if prefix else '：補正前'));ax.grid(axis='y',alpha=.15)
    fig.suptitle('図1　旧20名と新8名の音声特徴の分布',fontsize=18)
    fig.text(.5,.015,'1点＝被験者1名の6回答平均。箱＝中央50%、横線＝中央値。全28名の点を表示。\n82.1%設定で抽出。補正後は基準音声との差を安定化して除算した値（質問補正・尺度変換前）。',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.08,1,.95]);savefig(fig,'図1_旧20名と新8名_特徴分布')
    for matched in [False,True]:
        data=d[d.score.between(28,52)] if matched else d
        fig,axs=plt.subplots(2,3,figsize=(13,8.4))
        for row,prefix in enumerate(['','relative_']):
            for col,(f,name,unit) in enumerate(FEATURES):
                ax=axs[row,col];scale=100 if not prefix and unit=='%' else 1
                for cohort,color,mark,label in zip(['old20','new8'],COLORS,['o','^'],['旧群','新群']):
                    z=data[data.cohort==cohort];rho=spearmanr(z[prefix+f],z.score).statistic
                    ax.scatter(z.score,z[prefix+f]*scale,color=color,marker=mark,s=45,label=f'{label} n={len(z)}：ρ={rho:.3f}',alpha=.85)
                ax.set_xlabel('ペーパーテスト得点');ax.set_ylabel('基準音声に対する相対差' if prefix else unit);ax.set_title(name+('：補正後' if prefix else '：補正前'));ax.legend(fontsize=9);ax.grid(alpha=.15)
        title='図3　得点範囲28～52点に限定した比較' if matched else '図2　音声特徴とペーパーテスト得点の関係'
        fig.suptitle(title,fontsize=18)
        note='同じ得点範囲の旧8名と新8名。個々の点数・クラス構成を完全に一致させた比較ではない。' if matched else '旧20名：低7・中6・高7／新8名：低5・中3・高0。得点範囲・クラス構成が異なる。'
        fig.text(.5,.015,'1点＝被験者1名の6回答平均。ρ＝Spearman順位相関。82.1%設定による探索的な比較。\n'+note,ha='center',fontsize=10)
        fig.tight_layout(rect=[0,.08,1,.95]);savefig(fig,'図3_得点範囲をそろえた相関比較' if matched else '図2_得点と音声特徴_補正前後')
    raw=[];ct=[];mt=[]
    for f,name,unit in FEATURES:
        scale=100 if unit=='%' else 1
        raw.append({'特徴量':name,'旧20名':f'{d[d.cohort=="old20"][f].median()*scale:.3f} {unit}','新8名':f'{d[d.cohort=="new8"][f].median()*scale:.3f} {unit}'})
        cc={'特徴量':name};mc={'特徴量':name}
        for prefix,label in [('', '補正前'),('relative_','補正後')]:
            for cohort,cl in [('old20','旧20名'),('new8','新8名')]:
                z=d[d.cohort==cohort];cc[cl+'・'+label]=f'{spearmanr(z[prefix+f],z.score).statistic:.3f}'
                z=z[z.score.between(28,52)];mc[('旧8名' if cohort=='old20' else '新8名')+'・'+label]=f'{spearmanr(z[prefix+f],z.score).statistic:.3f}'
        ct.append(cc);mt.append(mc)
    report=f'''# 旧20名と新8名の音声特徴の傾向比較

## 比較条件

82.1%設定（alpha=.425、cap=25 dB、shift=+1 dB、間の結合.20秒、最小活動長.08秒）で再測定した既存データを使用。原音やモデルを変更せず、追加学習は行っていない。被験者ごとに6回答を平均し、28名単位で比較した。120回答と48回答をそれぞれ独立な人数として扱っていない。

発声待ち時間は切り出し録音開始から最初に検出した活動まで。連続発話時間はVADで結合した活動区間の平均長。内部発話割合は最初から最後の活動までに占める活動時間の割合。声・息・雑音を完全に識別した値ではない。

補正後は（回答−同じ人の基準値）／（基準値の絶対値＋安定化定数）。比較図の安定化定数は全28名の基準値絶対値の中央値×.1、最小.001で共通化した記述統計用の値。質問別中央値補正・RobustScalerは適用していない。LOPO推定時は学習側だけで定数を計算するため、本図は各分割の分類器入力そのものではない。

## 1．特徴の大きさ

各人の6回答平均を求めた後の群内中央値。

{table(pd.DataFrame(raw))}

発声待ち時間の群中央値はほぼ同じ。新群は連続発話時間がやや短い一方、内部発話割合が高い。これは矛盾ではなく、一続きの活動が短くても、その間のポーズが短ければ発話割合は高くなる。ただし、この比較だけで実際の区切り方や心理状態を断定しない。

![分布](図1_旧20名と新8名_特徴分布.png)

## 2．得点の高い人ほど特徴値が大きいか

Spearman順位相関。正なら得点が高いほど特徴値が大きい方向、0付近なら順位の関連が弱い。

{table(pd.DataFrame(ct))}

- 旧群では補正前の連続発話時間・内部発話割合が得点と正に関連している。
- 新群でも補正前の連続発話時間は正に関連するが、発声待ち時間と内部発話割合は関連が弱い。
- 新群の連続発話時間は基準音声補正後に相関が0.932から0.038へ変化する。今回の補正が得点との対応を弱めた可能性があるが、真の理解度情報を失ったと断定できない。
- この設定は同じ28名の分類結果から選んだ探索設定。相関は独立な再現の証拠ではなく、相関の高い特徴なら必ず分類が改善するという意味でもない。

![得点との関係](図2_得点と音声特徴_補正前後.png)

## 3．得点範囲をそろえるとどうなるか

新群と同じ28～52点に限定すると旧群は8名になる。

{table(pd.DataFrame(mt))}

旧群の連続発話時間の補正前相関は全20名の0.720から、得点範囲を限定した8名では0.229となる。したがって、旧20名の強い関連には広い得点範囲・高理解度者を含む構成も影響している可能性がある。旧8名と新8名は同じ得点範囲でもラベル比率が異なり、厳密な得点マッチングや原因の統制ではない。

![範囲限定](図3_得点範囲をそろえた相関比較.png)

## 結論と統計上の注意

「旧群と新群ですべての特徴の傾向が逆」という結果ではない。補正前の連続発話時間は両群で正の関連がある一方、内部発話割合と基準音声補正後の関連は一致していない。群の得点範囲と補正方法の両方を区別して考える必要がある。

既存の44項目の群間比較（Mann–Whitney U、BH補正）ではq<.05の差はなかった。今回の図から有意な群差や相関係数同士の有意差を主張しない。新群は8名のみで高ラベルもなく、関連の推定は不安定。新8名が悪いデータだと判断する根拠にはならない。

## 出力・再実行

図1～3をPNG/PDFで保存。被験者別特徴量、中央値・四分位範囲等の分布統計、相関係数をCSV保存。相関CSVのp値は未補正で、探索的な参考値。

`./rakuten-env/bin/python 20261029/cohort_feature_comparison/compare.py`

入力：`../six_step_diagnostics/04_participant_descriptives.csv`。統計結果の参照：`../six_step_diagnostics/04_cohort_comparisons.csv`。
'''
    (OUT/'旧20名と新8名_音声特徴比較.md').write_text(report,encoding='utf-8')
    print(table(pd.DataFrame(raw)));print(table(pd.DataFrame(ct)))
if __name__=='__main__':main()
