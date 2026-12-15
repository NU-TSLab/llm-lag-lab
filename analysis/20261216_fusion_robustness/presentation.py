"""Create the minimal Japanese report and figures from validated result tables."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from core import OUT,T,N,require

JP={'text':'テキスト単独','audio':'音声単独','fusion80':'融合 α=.8','fusion50':'融合 α=.5','nested':'入れ子選択'}
POL={'vad':'VAD','formula':'補正式'}
MET={'accuracy':'正解率','macro_f1':'Macro-F1','mid_recall':'中の再現率','correct':'正解人数'}

def read(n):return pd.read_csv(T/n)
def save(f,name):
    with (OUT/'figures'/name).open('xb') as b:f.savefig(b,format='png',dpi=175)
    plt.close(f)

def figures(v,f,q):
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.spines.top':False,'axes.spines.right':False,
                         'axes.unicode_minus':False,'font.size':11})
    fig,ax=plt.subplots(2,2,figsize=(10.8,6.5),layout='constrained')
    for i,(g,title) in enumerate([(v,'VAD 243条件'),(f,'補正式 7条件')]):
        for j,(m,unit) in enumerate([('correct','正解人数の差（人）'),('macro_f1','Macro-F1の差')]):
            z=ax[i,j];k='delta_'+m
            for nm,ls,color in [('fusion80','-','#157a73'),('fusion50',':','#a96637'),('nested','--','#67508a')]:
                val=np.sort(g.loc[g['mode'].eq(nm),k])
                z.step(np.r_[val[0],val],np.arange(len(val)+1)/len(val)*100,where='post',ls=ls,color=color,lw=2,label=JP[nm])
            z.axvline(0,color='#555',lw=.8)
            z.set(title=f'{title}｜{unit}',xlabel='融合−音声単独',ylabel='その差以下の条件（%）' if j==0 else None,ylim=(-2,102))
            z.grid(axis='y',alpha=.22)
    ax[0,1].legend(frameon=False,fontsize=9,loc='lower right')
    fig.suptitle('音声設定を変えたとき、融合の差はどれだけ動くか｜32名LOPO',fontweight='bold')
    save(fig,'robustness_distribution.png')
    if q.run.nunique()>1:
        fig,ax=plt.subplots(1,2,figsize=(9.8,4),layout='constrained')
        for method,color in [('text','#79589b'),('fusion80','#14796e')]:
            z=q[q['mode'].eq(method)].sort_values('run')
            for a,k in zip(ax,('correct','macro_f1')):
                a.plot(z.run,z[k],lw=2,marker='o',color=color,label=JP[method])
                a.set(xticks=q.run.unique(),xlabel='LLMの実行回（0＝既存）',ylabel=MET[k])
                a.grid(axis='y',alpha=.21)
        ax[0].legend(frameon=False)
        fig.suptitle('同じ2難易度を入力したときのLLM反復｜32名LOPO',fontweight='bold')
        save(fig,'llm_repeat_performance.png')

def main():
    require()
    v,f=read('vad_metrics.csv'),read('formula_metrics.csv')
    d=pd.concat([read('vad_deltas.csv'),read('formula_deltas.csv')])
    p=read('paired_differences.csv'); c=read('coefficient_summary.csv'); b=read('baseline_metrics.csv')
    r=read('llm_metrics.csv')
    j=json.loads((T/'llm_agreement.json').read_text())
    session=json.loads((T/'llm_repeat_status.json').read_text())
    figures(v,f,r)
    l=['# 音声×テキスト後段融合の追加検証（32名LOPO）','',
      '[事前条件](protocol.md)｜[再実行手順](再実行.md)｜[全出力一覧](inventory.md)','',
      '筆記テストの固定ラベルは低12・中9・高11。Rは内部発話割合で、発話速度ではない。音声のみ、α=.8、α=.5、入れ子選択で、6回答の集約・学習側の前処理・分類器を揃えた。','',
      '## 基準値の照合','',
      '| 方法 | 正解数 | Macro-F1 | 低の再現率 | 中の再現率 | 高の再現率 |','|---|---:|---:|---:|---:|---:|']
    for z in b.itertuples():
        l.append(f'| {JP[z.mode]} | {z.correct}/32 | {z.macro_f1:.3f} | {z.low_correct}/{z.low_true} | {z.mid_correct}/{z.mid_true} | {z.high_correct}/{z.high_true} |')
    rr=json.loads((T/'replay.json').read_text())
    l+=['',f'**照合済み。** 既存の被験者スコア、回答確率、重みとの差は最大 {rr["maximum_absolute_difference"]:.3g}。固定80%は25/32・.764。主設定で比率を内側で選んだ既存23/32もVAD側・補正式側で照合した。[予測](tables/baseline_predictions.csv)・[混同行列](tables/baseline_confusion.csv)・[再現検査](tables/replay.json)',
        '', '## タスク1｜VAD設定と補正式への依存','',
        '**目的・方法。** VAD 243条件、補正式7条件について、テキスト票は固定し音声側だけ変更。各条件で外側の被験者を除外して再学習し、入れ子では比率選択時の音声の前処理・学習にも外側・内側の評価者を入れなかった。VADの音声正解数と中の正解数、補正式の音声確率を既存値と照合。','',
        '| 条件 | 方式 | 正解数の最小–最大 | Macro-F1の最小–最大 |',
        '|---|---|---:|---:|']
    for k,g in [('VAD',v),('補正式',f)]:
        for name,h in g.groupby('mode',sort=False):
            l.append(f'| {k} | {JP[name]} | {h.correct.min()}–{h.correct.max()}/32 | {h.macro_f1.min():.3f}–{h.macro_f1.max():.3f} |')
    l+=['','音声のみとの差（最小、Q1、中央値、Q3、最大）。「以上」は同点を含む。','',
        '| 条件 | 方式 | 指標 | 差の5数要約 | 音声超え／同点／下回る | 音声以上 |',
        '|---|---|---|---|---:|---:|']
    for u in d.itertuples():
        form='.2f' if u.measure=='correct' else '.3f'
        parts='、'.join(format(x,form) for x in (u.minimum,u.q1,u.median,u.q3,u.maximum))
        l.append(f'| {POL[u.family]} | {JP[u.mode]} | {MET[u.measure]} | {parts} | {u.above}／{u.ties}／{u.below} | {(u.above+u.ties)}/{u.n}（{u.at_least_fraction:.1%}） |')
    a=d.query('mode=="fusion80" and measure=="correct"').set_index('family')
    z1,z2=a.loc['vad'],a.loc['formula']
    l+=['',f'**結論。** 固定80%が音声単独以上になったのは、正解人数ではVAD {int(z1.above+z1.ties)}/{int(z1.n)}条件、補正式 {int(z2.above+z2.ties)}/{int(z2.n)}条件。勝ち・同点・負けがあるため、音声単独より常に精度が高いとは言えない。','',
        '全体の結果が揺れる理由をクラス別に見るため、音声単独に対する固定80%の正解数を同一条件で比較した。','',
        '| 音声設定 | クラス | 改善／同点／悪化（条件数） | 正解人数差の中央値 |',
        '|---|---|---:|---:|']
    for g,setting in [(v,'VAD'),(f,'補正式')]:
        au=g[g['mode'].eq('audio')].set_index('condition')
        ft=g[g['mode'].eq('fusion80')].set_index('condition')
        for k,cls in [('low','低'),('mid','中'),('high','高')]:
            adv=ft[k+'_correct']-au[k+'_correct']
            l.append(f'| {setting} | {cls} | {(adv>0).sum()}／{(adv==0).sum()}／{(adv<0).sum()} | {adv.median():+g} |')
    l+=['','特に「中」の正解を増やす一方、「高」の正解を減らす方向が多くの条件で見られた。これらの条件は同じ被験者を使ったため、独立に再現した回数ではない。','',
        '![感度分布](figures/robustness_distribution.png)','',
        '[VAD：成績](tables/vad_metrics.csv)・[各人](tables/vad_predictions.csv)・[混同行列](tables/vad_confusion.csv)・[補正式：成績](tables/formula_metrics.csv)・[各人](tables/formula_predictions.csv)・[混同行列](tables/formula_confusion.csv)',
        '', '## タスク2｜対応ブートストラップで差を確認','',
        '**目的・方法。** 方向は固定80%−比較対象。固定した予測を同じ32被験者ごとに対応させ、復元抽出10,000回（seed 20261216）。正解率と中の再現率は両側正確McNemar、Macro-F1は被験者内の予測入替。各指標の2比較を1族としてBH補正した。','',
        '| 比較対象 | 指標 | 差［95%区間］ | p | BH q |','|---|---|---:|---:|---:|']
    for z in p.itertuples():
        scale=1 if z.measure=='macro_f1' else 100
        val='［'.join([f'{z.difference*scale:+.3f}',f'{z.ci_low*scale:+.3f}, {z.ci_high*scale:+.3f}］'])
        l.append(f'| {JP[z.reference]} | {MET[z.measure]}'+('（ポイント）' if scale==100 else '')+f' | {val} | {z.p:.4f} | {z.bh_q:.4f} |')
    l+=['','**結論。** テキスト単独より正解率・Macro-F1は高いが、音声単独との差は3指標いずれも区間にゼロを含む。中の再現率は音声単独より観測上2名多い一方、テキスト単独より3名少ない。区間にはLOPO再学習やLLM反復の揺れを含めていない。',
        '', '以前の4方式対照の報告とテキスト単独に対する正解率の未補正pは同じ。補正後qが異なるのは、今回指示された指標別2比較の族で補正したためであり、性能が新たに変わったわけではない。既存データで選んだα=.8の探索全体も補正していない。[差の詳細](tables/paired_differences.csv)・[各人の正誤](tables/paired_subjects.csv)',
        '', '## タスク3｜同一入力に対するLLMの揺れ','',
        '**目的・方法。** 同じ元プロンプト・パーサ・モデル・温度0.2で、難易度2値だけを研究室サーバーに送り5回追加。音声予測を固定したまま毎回のテキスト票と融合を計算。通信・推論エラーは「中」にせず、完全回だけを比較。']
    runs=j['complete_runs']
    if len(runs)>1:
        an,pe=j['answer'],j['participant_text']
        failed=sum(z['errors'] for z in session.get('runs',[]))
        fallback=sum(z['format_fallback'] for z in session.get('runs',[]))
        l+=['',f'有効な完全回は{len(runs)}/6回（既存の回0を含む）。新規実行の通信・推論エラーは{failed}件、形式が読めず元実装の規則で「中」としたのは{fallback}件。回答単位の平均ペア一致 **{an["mean_pair_agreement"]:.1%}**、全回完全一致 **{an["all_equal_fraction"]:.1%}**、Fleiss κ **{an["fleiss_kappa"]:.3f}**。被験者単位のテキスト判定のペア一致 **{pe["mean_pair_agreement"]:.1%}**、全回一致 **{pe["all_equal_fraction"]:.1%}**。','',
            '| 回 | テキスト正解数 | テキストMacro-F1 | 融合正解数 | 融合Macro-F1 | 「中」再現数 テキスト／融合 |',
            '|---:|---:|---:|---:|---:|---:|']
        for k,g in r.groupby('run'):
            a,b=g.set_index('mode').loc[['text','fusion80']].itertuples()
            l.append(f'| {k} | {a.correct}/32 | {a.macro_f1:.3f} | {b.correct}/32 | {b.macro_f1:.3f} | {a.mid_correct}/9／{b.mid_correct}/9 |')
        l+=['']
        for mode,g in r.groupby('mode',sort=False):
            l.append(f'- {JP[mode]}：{g.correct.min()}–{g.correct.max()}名（平均{g.correct.mean():.2f}名）、Macro-F1 {g.macro_f1.min():.3f}–{g.macro_f1.max():.3f}（平均{g.macro_f1.mean():.3f}）。')
        fe=j['participant_fusion80']
        l.append(f'- 参考：融合後の被験者判定の平均ペア一致は{fe["mean_pair_agreement"]:.1%}、全回一致は{fe["all_equal_fraction"]:.1%}。')
        l+=['','**結論。** 同じ入力・モデルでも反復の指標は同じとは限らない。範囲は今回の実行回の観測値で、被験者母集団や将来実行の区間ではない。','',
            '![実行ごとの分類成績](figures/llm_repeat_performance.png)']
    else:
        l+=['',f'**未実施、または比較可能な新規完全回なし。** 状態：{session["status"]}。別のモデルや数式では代用していない。']
    l+=['','[各回の通信・判定状況](tables/llm_runs.csv)・[各回の予測](tables/llm_predictions.csv)・[混同行列](tables/llm_confusion.csv)・[一致度](tables/llm_agreement.json)',
        '', '## タスク4｜音声モデルの係数','',
        '**目的・方法。** 32foldのRobustScaler後の多項ロジット係数を、クラス・特徴ごとに集計。符号一致率は最多符号の割合。','',
        '| クラス | 特徴 | 平均±SD | 最多符号（一致率） |','|---|---|---:|---:|']
    for u in c.itertuples():
        l.append(f'| {u.class_label} | {u.feature} | {u.mean:+.3f} ± {u.sd:.3f} | {"+" if u.dominant_sign>0 else "−" if u.dominant_sign<0 else "0"}（{u.sign_consistency:.1%}） |')
    l+=['','**結論。** 補正済みの待ち時間Tは主に「低」とそれ以外、平均連続発話時間Lは主に「高」とそれ以外を分ける方向に全foldで働いた。内部発話割合Rは平均係数が小さく、符号も揺れた。これはほかの入力を一定にしたロジット係数の記述であり、発話や理解度の因果を示さない。[全foldの係数](tables/coefficient_folds.csv)',
        '', '## 限界','',
        '- .8と現行音声条件は過去に同じ参加者を使って探索済み。独立確認ではない。設定数や再実行の回数を独立被験者数とは見なさない。',
        '- LOPOの学習者はfold同士で重なり、係数のSDは標準誤差ではない。筆記得点帯と発話の内容理解が同じことを前提にしない。',
        '- 低中高のしきい値は固定。元テキストの票割合は校正済み確率ではない。尺度化後の係数の大きさは当該モデル内の比較に限る。','']
    with (OUT/'report.md').open('x',encoding='utf-8') as w:w.write('\n'.join(l))

if __name__=='__main__':main()
