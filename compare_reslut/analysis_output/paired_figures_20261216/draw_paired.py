"""One named, paired slope chart per feature. Local recordings stay unchanged."""
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
BASE = ANALYSIS/'results'
EXTRA = ANALYSIS/'extra_correlations'
JOIN = ['id','condition','slot']
BASE_FEATURES = ('onset','run_mean','ratio')
FEATURES = {
    'onset': ('発声待ち時間','秒',1),
    'run_mean': ('平均連続発話時間','秒',1),
    'ratio': ('内部発話割合','%',100),
    'pause_median': ('回答途中のポーズの中央値','秒',1),
    'centroid_median': ('スペクトル重心の中央値','Hz',1),
    'pause_mean': ('回答途中のポーズの平均時間','秒',1),
    'pause_count': ('回答途中のポーズの回数','回／回答',1),
    'pause_p90': ('ポーズ長の90パーセンタイル','秒',1),
    'active_seconds': ('発話時間の合計','秒',1),
    'whole_ratio': ('録音全体の発話割合','%',100),
    'level_iqr': ('発話中の音量の変動幅','dB',1),
    'long_pauses_per_min': ('0.5秒以上のポーズ数（内部1分あたり）','回／分',1),
    'pitch_iqr_st': ('声の高さの変動幅','半音',1),
}


def names_and_features():
    raw = pd.read_csv(BASE/'音声ファイル対応_取扱注意.csv')
    raw['name'] = raw.source.map(lambda p:re.fullmatch(r'(.+)_q\d+[-_]\d+',Path(p).stem)[1])
    names = raw[['id','name']].drop_duplicates().set_index('id',verify_integrity=True)
    assert len(names)==14 and names.name.is_unique and len(raw)==196
    old=pd.read_csv(BASE/'特徴_回答別.csv')
    new=pd.read_csv(EXTRA/'追加特徴_回答別.csv')
    a=old[JOIN+list(BASE_FEATURES)].merge(new,on=JOIN,validate='one_to_one')
    a=a.merge(raw[JOIN+['name']],on=JOIN,validate='one_to_one')
    assert len(a)==196 and a.groupby(['name','condition']).slot.agg(set).eq(set(range(1,8))).all()
    assert a[list(FEATURES)].notna().all().all()
    order=list(BASE_FEATURES)+pd.read_csv(EXTRA/'条件と追加特徴の相関_全20候補.csv').nsmallest(10,'rank').feature.tolist()
    assert set(order)==set(FEATURES)
    return a,order


def distribute_labels(y, lo, hi):
    """Keep data points fixed; move only labels if they would overlap."""
    order=np.argsort(y,kind='stable')
    ys=(y[order]-lo)/(hi-lo)
    ix=np.arange(len(ys))
    shift=.048*ix
    a=IsotonicRegression(y_min=.036,y_max=.964-shift[-1]).fit_transform(ix,ys-shift)+shift
    loaded=np.empty_like(y)
    loaded[order]=lo+a*(hi-lo)
    return loaded


def draw(i,feature,s):
    label,unit,factor=FEATURES[feature]
    data=s[['easy','difficult']].to_numpy(float)*factor
    assert data.shape==(14,2)
    span=np.ptp(data)
    lo=max(0,float(data.min()-max(.02,.09*span)))
    hi=float(data.max()+max(.03,.09*span))
    if unit=='%':
        hi=min(100,hi)
    palette={'up':'#a34e26','down':'#176784','tie':'#697681'}
    d=data[:,1]-data[:,0]
    signs=np.where(abs(d)<1e-10,'tie',np.where(d>0,'up','down'))
    fig,ax=plt.subplots(figsize=(10.3,7.0))
    fig.subplots_adjust(top=.79,bottom=.17,left=.115,right=.95)
    fig.text(.115,.935,label,fontsize=22,weight='bold',color='#1b2c36')
    section='現行3特徴' if i<=3 else f'追加特徴：相関の絶対値 {i-3}位'
    fig.text(.117,.88,f'{section}  ｜  同じ14名・各条件7回答の平均',fontsize=11,color='#49616e')
    ax.set(xlim=(-.48,1.48),ylim=(lo,hi),xticks=[0,1],xticklabels=['easy（平易）','difficult（専門）'],ylabel=f'{label}（{unit}）')
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7,min_n_ticks=5))
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d9e3e8',linewidth=.8)
    ax.tick_params(axis='x',length=0,pad=12,labelsize=12)
    ax.tick_params(axis='y',length=0,pad=7,labelsize=10)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#9eb0b9')
    ax.axvline(0,color='#d7e1e6',linewidth=.9)
    ax.axvline(1,color='#d7e1e6',linewidth=.9)
    pos=[distribute_labels(data[:,k],lo,hi) for k in range(2)]
    for j,(name,(easy,diff),sign) in enumerate(zip(s.index,data,signs)):
        col=palette[sign]
        ax.plot([0,1],[easy,diff],color=col,lw=1.5,alpha=.67,zorder=3)
        ax.scatter([0,1],[easy,diff],color=col,s=29,edgecolors='white',linewidths=.6,zorder=5)
        for k in range(2):
            direction=-1 if k==0 else 1
            y=data[j,k]
            yt=pos[k][j]
            ax.plot([k,k+.055*direction,k+.123*direction],[y,y,yt],color=col,alpha=.42,lw=.8,zorder=4)
            ax.text(k+.139*direction,yt,name,ha='right' if k==0 else 'left',va='center',fontsize=9,
                    color=col,zorder=6,bbox=dict(facecolor='white',edgecolor='none',alpha=.90,pad=.38))
    up,down,tie=[sum(signs==s) for s in ('up','down','tie')]
    fig.text(.115,.086,f'専門条件で増加 {up}名',fontsize=10,color=palette['up'])
    fig.text(.37,.086,f'専門条件で減少 {down}名',fontsize=10,color=palette['down'])
    fig.text(.63,.086,f'同値 {tie}名',fontsize=10,color=palette['tie'])
    fig.text(.115,.042,'1本の線＝同じ被験者。名前は音声ファイルの表記。重なる名前だけ位置を調整しています。',
             fontsize=9,color='#49616e')
    return fig,data


def run():
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'pdf.fonttype':42})
    a,order=names_and_features()
    avg=a.groupby(['name','condition'])[order].mean()
    metrics=[]
    with PdfPages(HERE/'被験者名つき_全13特徴の比較.pdf') as pdf:
        for i,feature in enumerate(order,1):
            s=avg[feature].unstack('condition').sort_index()
            fig,x=draw(i,feature,s)
            label,unit,_=FEATURES[feature]
            fig.savefig(HERE/f'{i:02d}_{label}.png',dpi=215)
            pdf.savefig(fig)
            plt.close(fig)
            for person,(easy,diff) in zip(s.index,x):
                metrics.append(dict(feature=feature,label=label,unit=unit,name=person,
                                    easy=easy,difficult=diff,difficult_minus_easy=diff-easy,n_per_condition=7))
    table=pd.DataFrame(metrics)
    assert len(table)==13*14 and len(list(HERE.glob('*.png')))==13
    table.to_csv(HERE/'被験者別の描画値.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    run()
