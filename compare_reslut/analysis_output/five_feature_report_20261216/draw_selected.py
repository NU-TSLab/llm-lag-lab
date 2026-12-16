"""Render the five user-selected features using the existing paired correlations."""
from argparse import ArgumentParser
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
IN = HERE.parent/'report_assets_20261216/各特徴の相関.csv'
LABELS = {
    'ratio': '内部発話割合',
    'pause_median': '回答途中のポーズ長の中央値',
    'long_pause_fraction': '0.5秒以上のポーズが\n全ポーズ回数に占める割合',
    'onset': '発声待ち時間',
    'run_mean': '平均連続発話時間',
}


def signfmt(x):
    return f'{x:+.3f}'.replace('+','＋').replace('-','−')


def main(ten_only=False):
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'pdf.fonttype':42})
    t = pd.read_csv(IN).set_index(['group','feature'],verify_integrity=True)
    groups=('除外後10名',) if ten_only else ('全14名','除外後10名')
    assert all((g,k) in t.index for g in groups for k in LABELS)
    ink,mute,soft,warm = '#1c3441','#48636e','#47748a','#a54e28'
    fig,ax = plt.subplots(figsize=(11.4,6.05))
    fig.subplots_adjust(left=.305,right=.806 if ten_only else .72,top=.744,bottom=.205)
    fig.text(.046,.921,'選んだ5つの音声特徴と専門・平易条件の相関',fontsize=22,weight='bold',color=ink)
    subtitle = ('同じ被験者の2条件を比較 ｜ 4名を事後に除いた10名の参考分析'
                if ten_only else '同じ被験者の2条件を比較 ｜ 全14名と、4名を事後に除いた10名')
    fig.text(.047,.854,subtitle,fontsize=11.5,color=mute)
    ax.set(xlim=(-1,1),ylim=(-.57,4.57),xticks=[-1,-.5,0,.5,1])
    y=np.arange(4,-1,-1)
    ax.set_yticks(y,labels=LABELS.values(),fontsize=11,color=ink)
    ax.tick_params(axis='both',length=0,pad=8)
    ax.spines[['top','left','right']].set_visible(False)
    ax.spines.bottom.set_color('#bccdd3')
    ax.axvspan(-1,0,color='#fcf2e9',zorder=0)
    ax.axvspan(0,1,color='#eef5f7',zorder=0)
    ax.grid(axis='x',color='#ccdce3',zorder=1,linewidth=.8)
    ax.axvline(0,color='#637e8b',linestyle='--',linewidth=1.1,zorder=2)
    tx=ax.transAxes
    ax.text(.23,1.03,'専門条件で大きい',ha='center',transform=tx,color=warm,fontsize=10)
    ax.text(.77,1.03,'平易条件で大きい',ha='center',transform=tx,color=soft,fontsize=10)
    series=[('除外後10名','#255a70','D',0,1.198,'相関係数 ρ')] if ten_only else [
        ('全14名',soft,'o',.14,1.21,'● 全14名'),
        ('除外後10名',warm,'D',-.14,1.48,'◆ 除外後10名'),
    ]
    for g,color,marker,dy,xpos,desc in series:
        data=t.loc[g].loc[list(LABELS)]
        score=data.rho.to_numpy()
        bounds=np.vstack([score-data.low.to_numpy(),data.high.to_numpy()-score])
        assert (bounds>=0).all()
        ax.errorbar(score,y+dy,xerr=bounds,color=color,fmt=marker,markersize=6,
                    markeredgecolor='white',linewidth=1.55,capsize=3,zorder=3)
        ax.text(xpos,1.03,desc,ha='center',transform=tx,color=color,fontsize=11,weight='bold')
        for place,v in zip(y,score):
            ax.text(xpos,place,signfmt(v),ha='center',va='center',transform=ax.get_yaxis_transform(),
                    fontsize=12,color=color,weight='bold')
    ax.set_xlabel('話者ごとの差を除いた Spearman の順位相関 ρ',fontsize=11,color=mute,labelpad=8)
    fig.text(.048,.087,'横線：話者単位の95%ブートストラップ区間（事後除外・多重比較は考慮していない）。',
             fontsize=9.1,color=mute)
    fig.text(.048,.050,'表現条件との相関であり、理解度得点との相関ではない。',fontsize=9.1,color=mute)
    tag = '_除外後10名のみ' if ten_only else ''
    for ext in ('png','pdf'):
        fig.savefig(HERE/f'選んだ5特徴_専門平易条件との相関{tag}.{ext}',dpi=250,facecolor='white')
    plt.close(fig)
    cols=['n','rho','low','high']
    rows=pd.concat([t.loc[g].loc[list(LABELS),cols].assign(group=g,label=[v.replace('\n','') for v in LABELS.values()])
                    for g in groups])
    rows.to_csv(HERE/f'選んだ5特徴_相関の数値{tag}.csv',encoding='utf-8-sig',index_label='feature')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--ten-only',action='store_true')
    main(parser.parse_args().ten_only)
