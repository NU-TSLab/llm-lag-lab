from common import *
os.environ['MPLCONFIGDIR']=str(OUT/'runtime_cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import spearmanr
font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})

def main():
    z=pd.read_csv(OUT/'target_alignment/participant_target_profiles.csv');z=z[z.profile=='primary'];old=z[z.cohort=='old20'];new=z[z.cohort=='new8'];matched=old[old.paper_score.between(28,52)]
    fig,axes=plt.subplots(2,2,figsize=(11,8.4))
    specs=[(old,'paper_score','content_mean','A　旧20名・全得点範囲','#2563eb'),(new,'paper_score','content_mean','B　追加8名','#d97706'),
           (matched,'paper_score','content_mean','C　旧群から同じ28〜52点の8名','#2563eb'),(new,'paper_direct_equal_question','content_mean_direct','D　追加8名・口頭に直接対応する筆記設問','#059669')]
    for ax,(part,x,y,title,color) in zip(axes.ravel(),specs):
        xx=part[x].to_numpy()*(100 if x=='paper_direct_equal_question' else 1);yy=part[y].to_numpy();rho=spearmanr(xx,yy).statistic
        ax.scatter(xx,yy,color=color,s=55,alpha=.85);ax.set(xlim=(0,100),ylim=(-.1,2.1),ylabel='口頭回答の平均内容点（0〜2）',xlabel='筆記の総合得点（100点満点）' if x=='paper_score' else '対応筆記設問の正答率（設問別平均、%）',title=f'{title}\nSpearman ρ={rho:.3f}、n={len(part)}')
        if x=='paper_score':ax.axvspan(28,52,color='#9ca3af',alpha=.12,zorder=-1)
        ax.grid(alpha=.15);ax.set_axisbelow(True)
        if title.startswith('B'):
            for (score,value),group in part.groupby([x,y]):
                left=bool(score==28)
                ax.annotate(','.join(group.participant_id),(score,value),xytext=(-8,8) if left else (5,8),ha='right' if left else 'left',textcoords='offset points',fontsize=8)
    fig.suptitle('図7　筆記と口頭回答の対応：得点範囲と出題内容を分けて確認',fontsize=14)
    fig.text(.5,.01,'内容点はAI暫定採点。A〜Cの灰色帯は28〜52点。Dは直接対応する筆記問題のないq3を除く。群の不良や因果関係を証明する図ではない。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.95))
    for ext in ['png','pdf','svg']:fig.savefig(new_path(f'figures/図7_筆記得点と口頭回答の対応_得点範囲調整あり_表示調整版.{ext}'),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
if __name__=='__main__':main()
