from shared import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':12,'axes.unicode_minus':False})
f,(a,b)=plt.subplots(1,2,figsize=(13,5.4))
f.subplots_adjust(left=.105,right=.965,top=.73,bottom=.24,wspace=.48)
blue='#165989';teal='#158176';orange='#ba5623';ink='#142e48'
f.text(.035,.915,'文字起こしなしの話速指標  ｜  表現条件の違いと理解度推定',fontsize=19,color=ink,weight='bold')
f.text(.035,.84,'3方式とも平易条件で値が大きかったが、既存の2特徴に追加しても正解人数は増えなかった。',color=ink)
p=get('pilot').query('n==10').set_index('feature')
e=get('active_time_posthoc').query('n==10').set_index('key')
mt=get('metrics').set_index(['mode','key'])
ys=np.arange(3)
for j,(z,c,l) in enumerate([(p,blue,'ポーズ込み'),(e,orange,'活動時間で換算')]):
    v=z.loc[list("NVE"),"rho"].to_numpy()
    a.barh(ys-.175+j*.35,v,.32,color=c,label=l)
    for i,t in enumerate(v):a.text(t+(.024 if t>0 else -.024),i-.175+j*.35,f'{t:+.3f}',ha='left' if t>0 else 'right',va='center',size=11)
a.set(xlim=(-.66,1.07),yticks=ys,yticklabels=['音節核','母音核','振幅包絡線'],ylim=(2.6,-.6),xticks=[-.5,0,.5,1])
a.set_title('予備10名  ｜  平易・専門条件との順位相関',color=ink,pad=12)
a.axvline(0,color=ink,lw=.7)
ys=np.arange(4)
for j,(mode,c,l) in enumerate([('audio',blue,'音声のみ'),('fusion80',teal,'テキストと統合')]):
    v=[mt.loc[(mode,k),'correct'] for k in ['TL','TLN','TLV','TLE']]
    b.barh(ys-.175+j*.35,v,.32,color=c,label=l)
    for i,t in enumerate(v):b.text(t+.45,i-.175+j*.35,str(t),va='center',size=11)
b.set(xlim=(0,32),yticks=ys,yticklabels=['2特徴のみ','＋音節核','＋母音核','＋振幅包絡線'],ylim=(3.6,-.6),xticks=[0,8,16,24,32])
b.set_title('32名 LOPO  ｜  正解人数（人）',color=ink,pad=12)
for ax in (a,b):
    ax.set_axisbelow(True);ax.grid(axis='x',color='#dae1ea');ax.tick_params(length=0)
    for s in ax.spines.values():s.set_visible(False)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.10),frameon=False,ncol=2,fontsize=11)
f.text(.5,.035,'左：正は平易条件で大きい。10名は事後選択。　右：2特徴＝発声待ち時間と平均連続発話時間。追加はポーズ込み、統合は音声80%。',ha='center',size=10)
with (H/'figures/summary.png').open('xb') as out:f.savefig(out,format='png',dpi=240)

