"""Publication graphics from the saved tables; no model training."""
from pathlib import Path
import os,sys
os.umask(0o077)
root=Path(__file__).resolve().parent
out=root/sys.argv[1]
assert out.resolve().parent==root
os.environ['MPLCONFIGDIR']=str(out/'cache')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':12,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.unicode_minus':False,'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlepad':14})
blue='#185988'; teal='#007b72'; orange='#b54a17'; ink='#152f46'
def read(k):return pd.read_csv(out/'tables'/(k+'.csv'))
def export(f,key,note):
    f.text(.5,.025,note,ha='center',size=10,color='#40566c')
    for suf in ['png','pdf']:
        path=out/'figures'/(key+'.'+suf)
        assert not path.exists()
        f.savefig(path,dpi=300,bbox_inches='tight',pad_inches=.16)
    plt.close(f)
def fig(title,n=1,w=11,h=5):
    f,ax=plt.subplots(1,n,figsize=(w,h))
    f.suptitle(title,fontweight='bold',fontsize=17,color=ink,y=.99)
    f.subplots_adjust(top=.8,bottom=.22,wspace=.36)
    return f,ax
p=read('paired')
a=p[p.design=='LOPO'];b=p[p.design=='5fold']
f,ax=fig('音声特徴を加えたときの正解人数（32名）',h=6.2)
ax.set_yticks(range(8),['テキストのみ','＋ A','＋ B','＋ C','＋ A・B','＋ A・C','＋ B・C','＋ A・B・C'])
ax.invert_yaxis()
for j,(d,col,name) in enumerate([(a,blue,'1名ずつ評価（LOPO）'),(b,orange,'5分割 10回の平均 ± 標準偏差')]):
    yy=np.arange(8)+.16*(2*j-1)
    sd=d.sd_accuracy.fillna(0)*32
    ax.errorbar(d.mean_correct,yy,xerr=sd,fmt='o' if not j else 's',capsize=3,color=col,label=name)
    for v,u,w in zip(d.mean_correct,yy,sd): ax.text(v+w+.43,u,f'{v:g}',va='center',color=col,fontsize=10)
ax.axvline(14,c='grey',ls=':',zorder=0)
ax.set(xlim=(0,32),xticks=range(0,33,4),xlabel='正解人数（名）')
ax.grid(axis='x',alpha=.15)
ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,frameon=False)
export(f,'01_performance','A：発声待ち時間　 B：平均連続発話時間　 C：内部発話割合　｜　音声追加時はテキスト20%・音声80%')
mat=read('confusion').query('design=="LOPO"')
f,axes=fig('筆記の得点帯ごとにみた判定の変化（32名 LOPO）',3,12,4.9)
cmap=LinearSegmentedColormap.from_list('count',['#f4f7fa',blue])
for ax,k,title in zip(axes,['text','B','ABC'],['テキストのみ','＋平均連続発話時間','＋音声3特徴']):
    m=mat.loc[mat.model==k,'count'].to_numpy().reshape(3,3)
    ax.imshow(m,cmap=cmap,vmin=0,vmax=12)
    ax.set(title=title+'  '+str(m.trace())+'/32',xlabel='予測',ylabel='筆記',xticks=range(3),yticks=range(3),xticklabels=list('低中高'),yticklabels=list('低中高'))
    for i,j in np.ndindex(3,3):
        ax.text(j,i,str(m[i,j]),ha='center',va='center',fontsize=18,color='white' if m[i,j]>=7 else ink)
export(f,'02_confusion','単位：名　｜　左上から右下の対角線が正解　｜　筆記：低12名、中9名、高11名')

f,ax=fig('本人の音声と別人の音声で、正解人数はどう変わるか',h=5.2)
s=read('controls')
z=read('shuffle_metrics')
x=np.arange(1,11)
ax.axhline(14,c=orange,ls='--',lw=2,label='テキストのみ（14名）')
ax.plot(x,s.real,'o-',c=blue,lw=2,label='本人の音声を追加')
ax.errorbar(x,s.shuffle,yerr=[s.shuffle-s.shuffle_025,s.shuffle_975-s.shuffle],color=teal,fmt='s',capsize=5,label='別人の音声を追加（平均・中央95%範囲）')
ax.set(xlabel='被験者の分け方（5分割）',ylabel='正解人数（名）',xticks=x,ylim=(0,32),yticks=range(0,33,4))
ax.grid(axis='y',alpha=.15)
ax.legend(ncol=3,frameon=False,fontsize=10,loc='upper center')
export(f,'03_control','各分割で学習側・評価側を別々に100回入れ替え、毎回再学習。縦線は入れ替えによる変動で、信頼区間ではない。')
people=read('people')
f,axes=fig('筆記の得点帯と通常会話からの変化（32名）',3,12,5.2)
for ax,k,name in zip(axes,'ABC',['発声待ち時間','平均連続発話時間','内部発話割合']):
    for j,(g,color) in enumerate(zip('低中高',[blue,orange,teal])):
        v=people.loc[people.truth==g,k].to_numpy()
        ax.scatter(j+np.linspace(-.16,.16,len(v)),v,color=color,s=39,alpha=.8)
        ax.hlines(np.median(v),j-.28,j+.28,colors=ink,lw=2.4)
    ax.axhline(0,c='grey',ls=':',lw=.9)
    ax.set(title=name,xticks=range(3),xticklabels=['低','中','高'],xlabel='筆記の得点帯',ylabel='補正後の相対差')
export(f,'04_features','1点＝1名の6回答平均、横棒＝中央値。通常会話と同じなら0、値が大きいほど通常会話より長い／割合が高い。縦軸は図ごとに異なる。')

f,ax=fig('音声3特徴を加えたときの正誤の変化（32名 LOPO）',w=10,h=4.8)
left=np.zeros(3)
for k,color in zip(['両方正解','改善','悪化','両方誤り'],[blue,teal,orange,'#687785']):
    v=np.array([sum((people.truth==q)&(people.group==k)) for q in '低中高'])
    ax.barh(np.arange(3),v,left=left,label=k,color=color,height=.63)
    for i,n in enumerate(v):
        if n:ax.text(left[i]+n/2,i,str(n),color='white',va='center',ha='center',fontsize=16)
    left+=v
ax.set(yticks=range(3),yticklabels=['低 12名','中 9名','高 11名'],xlabel='人数（名）',xticks=range(13))
ax.invert_yaxis()
ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
export(f,'05_changes','改善：テキストだけでは誤り、音声を加えて正解　｜　悪化：テキストだけでは正解、音声を加えて誤り')
