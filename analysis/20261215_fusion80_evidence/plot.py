"""Visualize the effect of keeping the fusion at text20/audio80."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
df=pd.read_csv(P/'tables/metrics.csv')
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.spines.top':False,'axes.spines.right':False,
                     'axes.unicode_minus':False,'font.size':10.5})
fig,axs=plt.subplots(1,2,figsize=(11,4.9),sharey=True,layout='constrained')
pal={'text':'#896a9e','audio':'#426789','early':'#7b817b','late50':'#bb9369','late80':'#d14e2f'}
nam={'text':'先行テキスト','audio':'音声のみ','early':'5特徴連結','late50':'後段50:50','late80':'後段（テキスト20：音声80）'}
x=np.arange(3)
for ax,var,title in zip(axs,['accuracy','mid_recall'],['全体の正解率','筆記「中」の再現率']):
    for j,(method,z) in enumerate(df.groupby('method',sort=False)):
        pos=x+(j-2)*.16
        pct=z[var]*100
        ax.bar(pos,pct,width=.15,color=pal[method],label=nam[method],zorder=2)
        for i,(_,r) in enumerate(z.iterrows()):
            a,b=(r.correct,r.n) if var=='accuracy' else (r.mid_correct,r.mid_true)
            ax.annotate(f'{int(a)}/{int(b)}',(pos[i],pct.iloc[i]),xytext=(0,3),textcoords='offset points',ha='center',fontsize=7)
    ax.set_xticks(x,['旧28名LOPO','32名LOPO','旧20学習→追加8評価'])
    ax.set(title=title,ylim=(0,106),yticks=[0,20,40,60,80,100])
    ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('割合（%）')
fig.suptitle('音声80％の後段融合：評価条件ごとの成績',fontweight='bold')
fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False,fontsize=9)
with (P/'figures/fixed_fusion_comparison.png').open('xb') as f:fig.savefig(f,dpi=170,format='png')
