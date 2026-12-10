"""Describe the association between written score and acoustic features at person level."""
import argparse
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'analysis/20261210_lopo32'
ITEMS = {'uniform': '均一4点', 'inverse': '正答率の逆数配点', 'linear': '不正解率で加点'}
FEATURES = {'onset': ('発声待ち時間', '秒', 1.), 'run_mean': ('平均連続発話時間', '秒', 1.),
            'ratio': ('内部発話割合', '%', 100.)}


def main(source, out):
    out.mkdir(parents=True, exist_ok=False)
    # All generated files, including the font cache, stay outside the prior results.
    os.environ['MPLCONFIGDIR'] = str(out/'.matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, font_manager
    from matplotlib.lines import Line2D
    import numpy as np
    import pandas as pd
    from scipy.stats import pearsonr, spearmanr

    features = pd.read_csv(source/'features_192_answers.csv')
    group = features.groupby('participant_id', sort=True)
    assert len(features)==192 and len(group)==32 and group.size().eq(6).all()
    assert group.question_id.nunique().eq(6).all() and group.cohort.nunique().eq(1).all()
    cols = list(FEATURES)
    normals = [f'normal_{k}' for k in cols]
    assert np.isfinite(features[cols+normals].to_numpy()).all()
    assert group[normals].nunique().eq(1).all().all()
    baseline = group[normals].first().to_numpy()
    floor = np.maximum(.1*np.median(np.abs(baseline),axis=0),.001)
    raw = features[cols].to_numpy(float)
    ref = features[normals].to_numpy(float)
    for j,k in enumerate(cols):
        features[f'raw_{k}'] = raw[:,j]
        features[f'relative_{k}'] = (raw[:,j]-ref[:,j])/(np.abs(ref[:,j])+floor[j])

    acoustic=[f'{kind}_{k}' for kind in ['raw','relative'] for k in cols]
    people=features.groupby('participant_id',sort=True)[acoustic+normals].mean()
    people['cohort']=group.cohort.first()
    score_rows=pd.read_csv(source/'participant_labels.csv')
    # `natural` only selects one record per score. No low/mid/high boundaries enter this analysis.
    score_rows=score_rows[score_rows.scoring.isin(ITEMS) & score_rows.boundary.eq('natural')]
    scores=score_rows.pivot(index='participant_id',columns='scoring',values='score').add_prefix('score_')
    assert scores.index.equals(people.index) and scores.shape==(32,3) and np.isfinite(scores.to_numpy()).all()
    people=people.join(scores,validate='one_to_one')
    new=people.cohort.eq('added4')
    assert int(new.sum())==4
    people.to_csv(out/'participant_scores_and_audio.csv',encoding='utf-8-sig')

    records=[]
    for scope, sub in [('all32',people),('prior28',people[~new])]:
        for kind in ['raw','relative']:
            for mode in ITEMS:
                for k in cols:
                    x=sub[f'score_{mode}']; y=sub[f'{kind}_{k}']; rho=spearmanr(x,y).statistic
                    records.append(dict(scope=scope, audio_processing=kind,scoring=mode,feature=k,n=len(sub),
                        spearman_rho=rho,pearson_r=pearsonr(x,y).statistic))
    stats=pd.DataFrame(records);stats.to_csv(out/'correlation_coefficients.csv',index=False,encoding='utf-8-sig')
    assert stats.shape==(36,7) and np.isfinite(stats[['spearman_rho','pearson_r']].to_numpy()).all()
    (out/'集計条件.md').write_text(f'''# 32名の筆記得点と音声特徴量の相関

- 元データは前回のLOPOに入力した `features_192_answers.csv` と `participant_labels.csv`。32名×6回答。今回の相関計算に低・中・高ラベルや予測確率は使っていない。
- 横軸は連続得点。均一4点、平滑化した正答率の逆数配点、不正解率に応じた加点の3種類。後者2つの配点は32名全員の正誤から計算した記述用の点数。従来28名だけの補助集計でも比較のため同じ配点を使用。
- 縦軸は各人の6回答の単純平均。基準音声による補正ありの場合は、まず1回答ずつ `(回答−基準音声)/(|基準音声|＋安定化定数)` を計算してから平均した。定数は `max(0.1×32名の基準特徴の絶対値の中央値, 0.001)`。発声待ち時間・平均連続発話時間・内部発話割合の順で {floor[0]:.6g}、{floor[1]:.6g}、{floor[2]:.6g}。補正値には秒や%の単位がない。
- 補正ありの図は**基準音声補正のみ**。前回のLOPOとは異なり、設問別中央値補正・尺度変換なし。従来と新規で同じ設問だと仮定せず、共通の式だけを適用。
- 相関係数は各人を独立の1点としたSpearmanの順位相関（同点は平均順位）。CSVにはPearsonの線形相関も記録。相関は記述的で、因果関係・モデル精度・改訂前後のテストの等価性を示すものではない。
- 発声待ち時間は質問終了からではなく、録音開始から最初の活動検出まで。新規4名の録音は前回と同じファイル対応（P029のq2は綴り違いを仮対応）。元データは変更なし。

再実行：`rakuten-env/bin/python -B analysis/scripts/lopo32_score_audio_correlations.py --out <未作成の出力先>`。
''',encoding='utf-8')

    plt.rcParams.update({'font.family':'Noto Sans CJK JP' if
        any(f.name=='Noto Sans CJK JP' for f in font_manager.fontManager.ttflist) else 'sans-serif',
        'axes.spines.top':False,'axes.spines.right':False,'font.size':11,'axes.labelcolor':'#243b4a',
        'xtick.color':'#344d5d','ytick.color':'#344d5d'})
    for kind, label in [('raw','補正なし'),('relative','基準音声補正あり')]:
        fig,axs=plt.subplots(3,3,figsize=(12.5,10.2),sharey='row',sharex='col')
        fig.subplots_adjust(left=.112,right=.969,bottom=.112,top=.808,hspace=.40,wspace=.30)
        fig.suptitle(f'筆記得点と音声3特徴の相関｜{label}',x=.08,y=.959,ha='left',fontweight='bold',fontsize=23,color='#183543')
        subtitle='1点＝被験者1名（32名・各6回答の平均）  ／  ρ：Spearmanの順位相関係数'
        fig.text(.081,.911,subtitle,fontsize=11,color='#344d5d')
        fig.legend(handles=[Line2D([],[],marker='o',color='none',markerfacecolor='#307994',markeredgecolor='white',markersize=9,label='従来28名'),
                            Line2D([],[],marker='D',color='none',markerfacecolor='#d27924',markeredgecolor='white',markersize=9,label='新規4名')],
                   loc='upper left',bbox_to_anchor=(.072,.893),frameon=False,ncol=2)
        for i,(k,(name,unit,scale)) in enumerate(FEATURES.items()):
            for j,(mode,title) in enumerate(ITEMS.items()):
                ax=axs[i,j]; y=people[f'{kind}_{k}']*(scale if kind=='raw' else 1.);x=people[f'score_{mode}']
                ax.grid(True,color='#e7edf1',linewidth=.7);ax.set_axisbelow(True);ax.margins(x=.10,y=.21)
                if kind=='relative': ax.axhline(0,color='#9caab3',ls='--',lw=.8,zorder=1)
                ax.scatter(x[~new],y[~new],s=39,c='#307994',edgecolors='white',linewidths=.55,alpha=.86,zorder=2)
                ax.scatter(x[new],y[new],s=68,marker='D',c='#d27924',edgecolors='white',linewidths=.65,zorder=3)
                pick=stats[(stats.scope=='all32')&(stats.audio_processing==kind)&(stats.scoring==mode)&(stats.feature==k)].iloc[0]
                ax.text(.06,.95,f'ρ = {pick.spearman_rho:+.3f}',transform=ax.transAxes,va='top',fontsize=11,fontweight='bold',
                    color='#183543',bbox={'boxstyle':'round,pad=.28','facecolor':'white','edgecolor':'#e7edf1','alpha':.96})
                if i==0:ax.set_title(title,fontsize=14,fontweight='bold',pad=10,color='#183543')
                if i==2:ax.set_xlabel('ペーパーテスト得点（100点換算）',labelpad=6,fontsize=10)
                if j==0:ax.set_ylabel(f'{name}\n（{unit if kind=="raw" else "補正値・単位なし"}）',labelpad=7,fontsize=11)
        note=('発声待ち時間：録音開始から最初に活動が検出されるまで。' if kind=='raw' else
              '点線は基準音声との差が0。設問別補正・標準化は適用していない。')
        fig.text(.08,.041,note,fontsize=10,color='#344d5d')
        fig.savefig(out/f'score_audio_{kind}.png',dpi=165,facecolor='white');plt.close(fig)

    print(stats.query('scope=="all32"').pivot(index=['audio_processing','feature'],columns='scoring',values='spearman_rho').round(4))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,default=BASE/'results')
    parser.add_argument('--out',type=Path,default=BASE/'score_audio_correlations');args=parser.parse_args();main(args.source,args.out)
