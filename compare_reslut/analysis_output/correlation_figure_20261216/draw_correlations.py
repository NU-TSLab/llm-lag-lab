"""Plot the current 3 and the 10 strongest additional condition correlations."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ANALYSIS=HERE.parent
sys.path.insert(0,str(ANALYSIS))
from analyze import sources, SEED
from extra_correlations import rho

CURRENT={
    'onset':'発声待ち時間',
    'run_mean':'平均連続発話時間',
    'ratio':'内部発話割合',
}
SHORT={
    'pause_median':'回答途中のポーズの中央値',
    'centroid_median':'スペクトル重心の中央値',
    'pause_mean':'回答途中のポーズの平均時間',
    'pause_count':'回答途中のポーズの回数',
    'pause_p90':'ポーズ長の90パーセンタイル',
    'active_seconds':'発話時間の合計',
    'whole_ratio':'録音全体の発話割合',
    'level_iqr':'発話中の音量の変動幅',
    'long_pauses_per_min':'0.5秒以上のポーズ数／内部1分',
    'pitch_iqr_st':'声の高さの変動幅',
}


def data():
    inv=pd.DataFrame(sources())
    n=inv.id.nunique()
    counts=inv.groupby('condition').size()
    per=inv.groupby(['id','condition']).size()
    assert n==14 and len(counts)==2 and per.eq(7).all() and len(per)==2*n
    assert inv.groupby('condition').id.nunique().eq(n).all()
    people=pd.read_csv(ANALYSIS/'results/特徴_話者別対応差.csv')
    rows=[]
    rng=np.random.default_rng(SEED)
    b=rng.integers(n,size=(10000,n))
    for feature,label in CURRENT.items():
        p=people.loc[people.feature.eq(feature)].sort_values('id')
        assert p.id.is_unique and len(p)==n and p.n_slots.eq(7).all()
        d=(p.easy-p.difficult).to_numpy()
        lo,hi=np.nanquantile(rho(d[b]),[.025,.975])
        rows.append(dict(feature=feature,label=label,rho=float(rho(d)),ci_low=lo,ci_high=hi,
                         group='現行',source_rank=np.nan))
    extra=pd.read_csv(ANALYSIS/'extra_correlations/条件と追加特徴の相関_全20候補.csv').sort_values('rank').iloc[:10]
    assert set(extra.feature)==set(SHORT) and extra.n_people.eq(n).all()
    assert extra.n_recording_pairs.eq(int(counts.easy)).all()
    for r in extra.itertuples():
        rows.append(dict(feature=r.feature,label=SHORT[r.feature],rho=r.rho,ci_low=r.ci_low,ci_high=r.ci_high,
                         group='追加',source_rank=r.rank))
    tab=pd.DataFrame(rows)
    return tab.assign(n_people=n,n_each_condition=int(counts.easy)),n,counts


def sgn(x):
    return f'{x:+.3f}'.replace('-','−').replace('+','＋')


def plot(t,n,counts):
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(13.0,8.5))
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=.325,right=.867,bottom=.134,top=.807)
    fig.text(.055,.95,'平易・専門条件と音声特徴量の相関',fontsize=24,weight='bold',color='#182731')
    fig.text(.057,.903,f'同じ{n}名を比較　｜　平易 {counts.easy}件 ＋ 専門 {counts.difficult}件（各人・各条件7回答）',
             fontsize=12,color='#45616d')
    ax.set(xlim=(-1,1),ylim=(13.65,-1.20),xticks=[-1,-.75,-.5,-.25,0,.25,.5,.75,1])
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#BFCCD2')
    ax.tick_params(axis='y',length=0,pad=12)
    ax.tick_params(axis='x',length=0,pad=7,labelsize=10)
    ax.axvspan(-1,0,color='#fbf4ed',alpha=.70,zorder=0)
    ax.axvspan(0,1,color='#eef6fa',alpha=.70,zorder=0)
    ax.grid(axis='x',color='#d4dfe4',linewidth=.8,zorder=1)
    ax.axvline(0,color='#506772',linestyle='--',linewidth=1.1,zorder=2)
    ax.axhline(2.67,color='#b9c9cf',linewidth=.9,zorder=2)
    ax.text(.24,1.022,'専門条件で大きい',ha='center',color='#a35226',fontsize=11,transform=ax.transAxes)
    ax.text(.76,1.022,'平易条件で大きい',ha='center',color='#156987',fontsize=11,transform=ax.transAxes)
    ax.text(1.095,1.022,'相関係数 ρ',ha='center',fontsize=11,weight='bold',color='#182731',transform=ax.transAxes)
    ty=ax.get_yaxis_transform()
    for y,section in [(-.79,'現行の3特徴'),(3.24,'追加の上位10特徴（|ρ|順）')]:
        ax.text(-.02,y,section,ha='right',va='center',transform=ty,color='#304957',
                weight='bold',fontsize=11,clip_on=False)
    yy=[0,1,2,*range(4,14)]
    ax.set_yticks(yy,labels=list(t.label),fontsize=11,color='#182731')
    for y,r in zip(yy,t.itertuples()):
        color='#166b89' if r.rho>=0 else '#ae572c'
        ax.hlines(y,r.ci_low,r.ci_high,color=color,alpha=.60,linewidth=1.9,zorder=3)
        ax.vlines([r.ci_low,r.ci_high],y-.09,y+.09,color=color,alpha=.60,linewidth=1.15,zorder=3)
        ax.scatter(r.rho,y,c=color,s=51,zorder=4,linewidth=.9,edgecolors='white')
        ax.text(1.095,y,sgn(r.rho),transform=ty,ha='center',va='center',color=color,
                fontsize=11,weight='bold',clip_on=False)
    ax.set_xlabel('話者ごとの差を除いた Spearman の順位相関 ρ',labelpad=9,fontsize=11,color='#334e5c')
    fig.text(.058,.058,'点：相関係数　　横線：話者単位の95%区間（多重比較補正なし）　　平易＝1、専門＝0',
             fontsize=9.5,color='#45616d')
    fig.text(.058,.027,'表現条件との相関であり、理解度得点との相関ではない。',fontsize=9.5,color='#45616d')
    for ext in ['png','pdf']:
        fig.savefig(HERE/f'平易専門と音声特徴の相関_現行3と追加10.{ext}',dpi=240)
    plt.close(fig)


if __name__=='__main__':
    t,n,counts=data()
    plot(t,n,counts)
    t.to_csv(HERE/'図の数値.csv',index=False,encoding='utf-8-sig')
    print(n,counts.to_dict())
    print(t[['label','rho','ci_low','ci_high']].round(3).to_string(index=False))
