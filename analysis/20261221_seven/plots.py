from base import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':12,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.unicode_minus':False,'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlepad':13})
blue='#165589';teal='#02796d';ochre='#b34b13';ink='#162d49'
def fig(t,n=1,w=11,h=5):
    f,axes=plt.subplots(1,n,figsize=(w,h))
    f.suptitle(t,fontweight='bold',fontsize=17,color=ink,y=.97)
    f.subplots_adjust(top=.77,bottom=.2,wspace=.32)
    return f,axes
def export(f,key,note):
    f.text(.5,.025,note,ha='center',size=10,color=ink)
    for ext in ['png','pdf']:
        path=H/'figures'/(key+'.'+ext)
        assert not path.exists()
        f.savefig(path,dpi=300,bbox_inches='tight',pad_inches=.14)
    plt.close(f)
m=get('main_metrics').set_index(['mode','key'])
rank='PFRSTWL'
f,axes=fig('同じ7特徴でも、表現条件と筆記得点では相関が異なる',2,11,5.7)
for j,(ax,x,t) in enumerate(zip(axes,[get('pilot').query('n==10'),get('main_corr').query('stage=="relative"')],['予備10名：平易・専門の違い','本実験32名：筆記得点（本人基準で補正）'])):
    v=x.set_index('feature').loc[list(rank),'rho']
    ax.barh(range(7),v,color=[blue if u>=0 else ochre for u in v],height=.52)
    for i,u in enumerate(v):
        ax.text(u+np.sign(u)*.025,i,f'{u:+.3f}',ha='left' if u>0 else 'right',va='center',color=ink)
    ax.axvline(0,color=ink,lw=.9)
    ax.set(yticks=range(7),yticklabels=[features[k] for k in rank] if not j else list(rank),xlim=(-1.28,1.28),title=t,xlabel='Spearman の順位相関係数')
    ax.invert_yaxis()
export(f,'01_correlations','左：＋は平易、−は専門で大きい（事後選択した10名）。右：＋は筆記得点が高い人ほど大きい。両者は異なる問い。')

f,ax=fig('予備実験で選んだ特徴は、32名の分類に役立ったか',w=11,h=5.3)
groups=['RPF','RF','RFS','TL','TLR']
for i,(mode,color,title) in enumerate(zip(['text','audio','fusion80'],['#637383',blue,teal],['テキストのみ','音声のみ','統合（音声80%）'])):
    vs=[14 if i==0 else m.loc[(mode,k),'correct'] for k in groups]
    x=np.arange(5)+(i-1)*.24
    bars=ax.bar(x,vs,.22,color=color,label=title)
    ax.bar_label(bars,padding=3)
ax.set(xticks=range(5),xticklabels=['上位3特徴\nP・F・R','重複整理後\nF・R','平均話速を加算\nF・R・S','全探索の上位\nT・L','従来の3特徴\nT・L・R'],ylabel='正解人数（名）',ylim=(0,32))
ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False)
ax.axvline(2.5,color='#8a99ab',ls='--')
export(f,'02_comparison','P：平均ポーズ長　F：ポーズ頻度　R：内部発話割合　S：平均話速　T：開始無音時間　L：平均連続発話時間　｜　32名 LOPO')
for key,caption in [('RF','予備実験の相関上位から選んだポーズ頻度・内部発話割合'),('TL','全探索で上位の開始無音時間・平均連続発話時間')]:
    f,axes=fig(caption+'（32名 LOPO）',3,12,5)
    f.subplots_adjust(wspace=.38)
    for ax,mode,title in zip(axes,['text','audio','fusion80'],['テキストのみ','音声のみ','統合']):
        z=get('main_confusion')
        k='text' if mode=='text' else key
        cm=z[(z['mode']==mode)&(z.key==k)].pivot(index='truth',columns='pred',values='count').loc[c.LABEL,c.LABEL].values
        ax.imshow(cm,cmap=LinearSegmentedColormap.from_list('a',['#f2f7fb',blue]),vmin=0,vmax=12)
        ax.set(xticks=range(3),yticks=range(3),xticklabels=c.LABEL,yticklabels=c.LABEL,title=f'{title}　{cm.trace()}/32',xlabel='モデルの予測',ylabel='筆記の得点帯')
        for i,j in np.ndindex(3,3):
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',size=17,color='white' if cm[i,j]>=7 else ink)
    export(f,'03_confusion_'+key,'各セルは人数。対角線が正解。筆記は低12名・中9名・高11名。統合はテキスト20%＋音声80%。')
f,axes=fig('7特徴から1つだけ取り除くと、正解人数はどう変わるか',2,12,5.8)
for ax,mode,t in zip(axes,['audio','fusion80'],['音声のみ','統合']):
    z=get('main_ablation')
    x=z[(z['mode']==mode)&(z.full==K)].set_index('removed').loc[list(K)]
    ax.barh(range(7),x.delta,height=.58,color=[teal if v>0 else ochre for v in x.delta])
    for i,r in enumerate(x.itertuples()):
        ax.text(r.delta+(.08 if r.delta>=0 else -.08),i,f'{r.delta:+d}',ha='left' if r.delta>=0 else 'right',va='center')
    ax.axvline(0,color=ink,lw=.8)
    ax.set(yticks=range(7),yticklabels=[features[k] for k in K] if mode=='audio' else ['']*7,xlim=(-6,2),title=t+'：7特徴で'+str(x.full_correct.iloc[0])+'名正解',xlabel='除外後 − 除外前（名）')
    ax.invert_yaxis()
export(f,'04_ablation','負の値はその特徴を除くと正解数が減ったことを、正の値は除くと増えたことを示す。32名 LOPO、毎回再学習。')
