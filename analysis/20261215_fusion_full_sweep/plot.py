"""Plot the ratio sweep and per-class trade-off on the same held-out people."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P=Path(__file__).resolve().parent
df=pd.read_csv(P/'sweep_101.csv')
ref=pd.read_csv(P/'reference.csv')
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.spines.top':False,'axes.spines.right':False,
                     'axes.unicode_minus':False,'font.size':11})
fig,axs=plt.subplots(1,2,figsize=(11.6,4.8),layout='constrained')
for n,ax in zip((28,32),axs):
    g=df[df.n_people.eq(n)].set_index('audio_percent')
    cv=ref[ref.n_people.eq(n)].set_index('model')
    ax.plot(g.index,g.correct,color='#137b77',lw=2,label='後段融合（全101通り）')
    ax.axhline(cv.loc['joint5','correct'],color='#795398',ls='--',lw=1.3,label='特徴量連結')
    ax.axhline(cv.loc['audio3','correct'],color='#5c6d7d',ls=':',lw=1.4,label='音声単独')
    ax.scatter([50,79],g.loc[[50,79],'correct'],s=46,zorder=5,c=['#a95a25','#d12e42'])
    for x,dy in [(50,10),(79,13)]:
        y=int(g.loc[x,'correct'])
        ax.annotate(f'{x}%：{y}/{n}',(x,y),xytext=(-10,dy),textcoords='offset points',ha='right')
    ax.set(xlim=(-1,101),ylim=(12,28),xticks=[0,20,40,50,60,79,100],xlabel='音声の考慮割合（%）',
           ylabel='正解人数' if n==28 else None,title=f'{n}名（'+('主分析）' if n==28 else '参考）'))
    ax.grid(axis='y',alpha=.22)
axs[0].legend(loc='lower right',fontsize=9,frameon=False)
fig.suptitle('元のテキスト判定と音声推定の比率を変えたときの正解人数',fontweight='bold')
fig.supxlabel('残りはテキストの割合。同じ被験者の保存予測を利用。79%は結果を見て選んだ探索値。',fontsize=9)
with (P/'fusion_accuracy_101.png').open('xb') as f:fig.savefig(f,format='png',dpi=180)
