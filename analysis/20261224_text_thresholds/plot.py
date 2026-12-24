from search import *
os=__import__('os')
os.environ['MPLCONFIGDIR']=str(H/'.mpl')
os.environ['XDG_CACHE_HOME']=str(H/'.cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.spines.top':False,'axes.spines.right':False,
                     'text.color':'#19334c','xtick.color':'#19334c','ytick.color':'#19334c','axes.edgecolor':'#8b99ac',
                     'font.size':13})
navy='#183456';green='#008377';orange='#bc5416';violet='#7150a4'
def savefig(f,name):
    with (H/(name+'.png')).open('xb') as fp:f.savefig(fp,format="png",dpi=190,facecolor='white',bbox_inches='tight',pad_inches=.28)
    plt.close(f)
def graph():
    data=pd.read_csv(H/"単一箇所の変更.csv")
    data=data[data.どこ.eq("平均高下限")&data.閾値.between(1.25,2.2)]
    f,(a,b)=plt.subplots(1,2,figsize=(14,6.7),gridspec_kw={'width_ratios':[1.2,1]})
    f.subplots_adjust(top=.75,bottom=.22,wspace=.23)
    f.text(.065,.925,'「高」の境界を下げると、誰の正解が増えるか',fontsize=23,weight='bold')
    f.text(.066,.854,'文章難易度 × 0.6 ＋ 専門語彙難易度 × 0.4　｜　1 未満は「低」に固定。6回答の最多票で判定（同票は中）',fontsize=13)
    for v,c in [(1.63,green),(2,navy)]:a.axvline(v,color=c,ls='--',lw=1.4)
    a.step(data.閾値,data.正解,where='pre',color=navy,lw=2.4)
    for v,n,col,dx,dy,desc in [(1.63,19,green,-38,17,'1.63：19名'),(2,16,navy,-15,17,'2.00：16名')]:
        a.scatter(v,n,s=78,color=col,zorder=4)
        a.annotate(desc,(v,n),xytext=(dx,dy),textcoords='offset points',color=col,weight='bold',fontsize=13)
    a.set(xlim=(1.25,2.2),ylim=(6,21),ylabel="正解人数（32名中）",xlabel='「高」とする平均点の下限')
    a.set_xticks([1.3,1.4,1.5,1.6,1.7,1.8,1.9,2,2.1,2.2])
    a.set_title('境界ごとの正解人数',loc='left',weight='bold',pad=14)
    x0=np.arange(3)
    for ofs,hi,col,name in [(-.18,2000,"#94aac3","元の境界  2.00"),(.18,1630,green,"変更後  1.63")]:
        p=vote(answers([1000,hi]));n=np.bincount(y[p==y],minlength=3)
        rect=b.bar(x0+ofs,n,width=.34,color=col,label=name)
        b.bar_label(rect,padding=4,fontsize=15,weight='bold')
    b.set_xticks(x0,['低（12名）','中（9名）','高（11名）'])
    b.set(ylim=(0,11),ylabel='正解人数',xlabel='筆記テストによる得点帯')
    b.set_title('得点帯別の正解人数',loc='left',weight='bold',pad=14)
    b.legend(loc='upper center',ncol=2,fontsize=11,frameon=False)
    for ax in [a,b]:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    f.text(.067,.047,'数式をそのまま適用した探索結果。LLMの出力ではない。32名の成績を見て選んだ境界のため、未知の人への精度とは区別する。',fontsize=11,color='#445b6f')
    savefig(f,'平均点の境界と正解人数')
if __name__=='__main__':graph()
