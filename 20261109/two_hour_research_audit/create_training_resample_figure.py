from common import *
os.environ['MPLCONFIGDIR']=str(OUT/'runtime_cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})

def main():
    df=pd.read_csv(OUT/'training_resample/summary.csv');fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,target,order,labels,title in [
      (axes[0],'participant',['audio','fusion','fusion_activity'],['音声のみ','テキスト＋音声','統合＋活動量S'],'被験者得点ラベルP：追加8名'),
      (axes[1],'answer',['question_fusion','question_fusion_activity','question_fusion_temporal5'],['テキスト＋音声','さらに活動量S','さらにポーズ頻度'],'回答内容ラベルQ：追加48回答')]:
        z=df[df.target==target].set_index('family').loc[order];bottom=np.zeros(3)
        for col,label,color in [('fraction_less_accurate','テキストより悪化','#dc2626'),('fraction_equal','同じ','#9ca3af'),('fraction_more_accurate','改善','#059669')]:
            v=z[col].to_numpy()*100;ax.barh(range(3),v,left=bottom,color=color,label=label)
            for i,value in enumerate(v):
                if value>5:ax.text(bottom[i]+value/2,i,f'{value:.1f}%',ha='center',va='center',color='white',fontsize=10)
            bottom+=v
        ax.set(yticks=range(3),yticklabels=labels,xlim=(0,100),xlabel='1,000回の訓練再抽出に占める割合',title=title);ax.invert_yaxis()
    axes[0].legend(ncol=3,bbox_to_anchor=(.0,-.24),loc='upper left',fontsize=9)
    fig.suptitle('図11　旧20名を再抽出して学習しても、追加群への改善は安定しない',fontsize=14)
    fig.text(.5,.005,'旧20名から20人分を復元抽出し、前処理・固定LRを再学習。追加8名は固定。未知参加者への成功／失敗確率ではない。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.94))
    for ext in ['png','pdf','svg']:fig.savefig(new_path(f'figures/図11_訓練再抽出_追加群での安定性.{ext}'),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
if __name__=='__main__':main()
