"""Compact static report figure from completed tables."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'


def draw():
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    A=pd.read_csv(OUT/'metrics.csv').query("route=='lopo32'").set_index(['mode','features'])
    B=pd.read_csv(OUT/'vad_drop_one_summary.csv').query("metric=='correct'").set_index(['mode','subset'])
    names=['3特徴すべて','待ち時間を除く','連続発話を除く','内部発話割合を除く']
    keys=['TLR','LR','TR','TL']
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),gridspec_kw={'width_ratios':[1.07,1]})
    ax=axes[0]
    for j,(mode,label,col) in enumerate([('audio','音声のみ','#256678'),('fusion80','テキスト20：音声80','#d08039')]):
        y=np.arange(4)+(j-.5)*.34
        z=[A.loc[(mode,k),'correct'] for k in keys]
        ax.barh(y,z,height=.31,label=label,color=col)
        for yi,zi in zip(y,z):ax.text(zi+.38,yi,str(zi),va='center',fontsize=9)
    ax.axvline(14,color='#777777',ls='--',linewidth=.95,label='先行テキストのみ：14名')
    ax.set(yticks=range(4),yticklabels=names,xlim=(0,33),xlabel='正解人数（32名LOPO）',title='現行設定で1特徴ずつ除く')
    ax.invert_yaxis();ax.legend(loc='lower center',bbox_to_anchor=(.5,-.34),fontsize=8,ncol=2)
    ax=axes[1]
    for i,(subset,feature) in enumerate(zip(keys[1:],names[1:])):
        v=B.loc[('fusion80',subset)]
        left=0
        for c,color,label in [('full_wins','#256678','3特徴の勝ち'),('ties','#bbbbbb','同点'),('full_loses','#d08039','除外した方が勝ち')]:
            n=int(v[c]);ax.barh(i,n,left=left,height=.54,color=color,label=label if not i else None)
            if n>=14:ax.text(left+n/2,i,str(n),ha='center',va='center',c='black' if c=='ties' else 'white',fontsize=10)
            left+=n
    ax.set(yticks=np.arange(3),yticklabels=names[1:],xlim=(0,243),xticks=[0,50,100,150,200,243],xlabel='設定数（同じ32名の再評価）',
           title='融合：発話検出243設定での比較')
    ax.invert_yaxis();ax.legend(loc='lower center',bbox_to_anchor=(.5,-.34),fontsize=8,ncol=3)
    fig.tight_layout(pad=1.45)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'3音声特徴を1つずつ除いた比較.png',dpi=220,bbox_inches='tight')


if __name__=='__main__':
    draw()
