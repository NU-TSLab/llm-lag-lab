"""Static scientific figures for the pre-specified comparisons."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from analyze import OUT,read,MODES
from lopo32_figures import plot_style

NAMES={'onset':'発声待ち時間','run_mean':'平均連続発話時間','ratio':'内部発話割合',
       'sentence_score':'文章難易度','vocabulary_score':'専門語彙難易度'}
COLORS={'低':'#237493','中':'#935b20','高':'#694694'}
FAMILIES={'raw':('音声・補正前','#8994a4'),'corrected':('音声・補正後','#188477'),'text':('テキスト','#886ca7')}

def save(f,name):
    with (OUT/'figures'/name).open('xb') as h:f.savefig(h,format='png',dpi=175)
    plt.close(f)

def coefficients():
    z=read('mixed_effects.csv').query('cohort_size==28 and mapping=="high"')
    fig,axs=plt.subplots(1,2,figsize=(12,6.0),layout='constrained',sharey=True)
    rows=['raw_onset','onset','raw_run_mean','run_mean','raw_ratio','ratio','sentence_score','vocabulary_score']
    for s,ax in zip(['within','between'],axs):
        for i,k in enumerate(rows):
            d=z[(z.feature==k)&(z.effect==s)].iloc[0]
            a,x,b=d.std_ci_low*.25,d.standardized*.25,d.std_ci_high*.25
            ax.errorbar(x,i,xerr=[[x-a],[b-x]],color=FAMILIES[d.family][1],fmt='o',capsize=3,elinewidth=1.3)
            if d.q<.05:ax.text(b+.022,i,'*',va='center',fontsize=12)
        ax.axvline(0,color='#354552',ls='--',lw=1)
        labels=[NAMES[r.removeprefix('raw_')]+('（補正前）' if r.startswith('raw_') else '（補正後）' if r in rows[:6] else '') for r in rows]
        ax.set(yticks=np.arange(len(rows)),yticklabels=labels,
               xlabel='筆記正答率＋25ポイントに対応する特徴値の差（SD）',
               title='同じ人の中で、設問を比べる' if s=='within' else 'テーマ平均の異なる人を比べる',xlim=(-.26,.63))
    axs[0].invert_yaxis()
    axs[1].legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=l) for l,c in FAMILIES.values()],loc='lower right',bbox_to_anchor=(1,-.25),ncol=3,frameon=False)
    fig.suptitle('同じ人の中の関連と、人と人の関連は違う｜28名×5テーマ・探索的')
    save(fig,'within_between_effects.png')

def panels(size):
    z=read('middle_all_predictions.csv').query('cohort_size==@size and mapping=="high"')
    ids=sorted(z.participant_id.unique());assert len(ids)==9
    fig,axs=plt.subplots(3,3,figsize=(12,8.9),layout='constrained')
    q=[f'q{i+1}' for i in range(6)];u=np.arange(6)
    for j,(ax,p) in enumerate(zip(axs.flat,ids)):
        s=z[z.participant_id==p]
        t=s[s['mode']=='audio'].set_index('question_id').loc[q]
        ax.set_title(f'{p}｜筆記総得点 {t.paper_total.iloc[0]}点',fontsize=12)
        for k,rate in enumerate(t.theme_rate):
            if np.isnan(rate):
                ax.add_patch(plt.Rectangle((k-.36,1.86),.72,.70,fc='#eceff2',ec='#a8afb8',ls='--'))
                ax.text(k,2.20,'—',ha='center',va='center',fontsize=11)
            else:
                ax.bar(k,.65*rate,bottom=1.88,width=.68,color='#559784',alpha=.8)
                ax.text(k,max(1.95,1.91+.65*rate),f'{rate:.0%}',ha='center',va='bottom',fontsize=9)
        for mm,m in enumerate(MODES):
            r=s[s['mode']==m].set_index('question_id').loc[q]
            for k,v in enumerate(r.answer_predicted):
                h=1.44-mm*.5
                ax.add_patch(plt.Rectangle((k-.345,h-.17),.69,.34,fc=COLORS[v],ec='none'))
                ax.text(k,h,v,ha='center',va='center',color='white',fontsize=9.3)
        ax.set(xlim=(-.55,5.55),ylim=(.16,2.69),xticks=u,xticklabels=q,yticks=[.44,.94,1.44,2.21],
               yticklabels=['統合','音声','テキスト','筆記率'] if j%3==0 else ['']*4)
        ax.tick_params(length=0)
        for h in ax.spines.values():h.set_visible(False)
    fig.suptitle(f'筆記「中」9名｜各テーマの筆記正答率と回答単位の予測（{size}名LOPO）',fontsize=15)
    axs[-1,1].legend(handles=[Patch(fc=c,label='予測：'+k) for k,c in COLORS.items()]+[Patch(fc='#eceff2',ec='#a8afb8',label='対応なし')],
                     loc='upper center',bbox_to_anchor=(.5,-.20),ncol=4,frameon=False,fontsize=9)
    save(fig,f'middle_9_panels_{size}.png')

def question_means():
    z=read('question_means.csv').query('cohort_size==28')
    fig,axes=plt.subplots(2,3,figsize=(11.5,6.8),sharex=True,layout='constrained')
    for i,(tag,title,c) in enumerate([('high','直接対応の5テーマ','#188477'),('high_mid','関連問題も含む6テーマ','#886ca7')]):
        a=z[z.mapping.eq(tag)]
        for j,(k,name) in enumerate(list(NAMES.items())[:3]):
            ax=axes[i,j]
            ax.scatter(a.mean_theme_rate*100,a[k],color=c,s=48)
            for r in a.itertuples(index=False):ax.annotate(r.question_id,(r.mean_theme_rate*100,getattr(r,k)),xytext=(5,2),textcoords='offset points')
            title0=title+'\n'+name if j==0 else name
            ax.set(title=title0,ylabel='補正後の平均',xlabel='テーマ別筆記正答率の平均（%）' if i==1 else '',xlim=(34,83))
    fig.suptitle('設問ごとの筆記正答率と音声｜旧28名の設問平均・記述のみ')
    save(fig,'question_average_audio_vs_paper.png')

if __name__=='__main__':
    plot_style()
    coefficients()
    panels(28)
    panels(32)
    question_means()
