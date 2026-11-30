"""Summarize when an acoustic addition helped in paired comparisons."""
from make_weekly_progress_figures import BLUE, INK, MUTED, TEAL, WHITE, line, np, pd, plt
from summarize_scoring_feature_search import PUB, HERE, page, save


def skin(ax):
    ax.grid(axis='y',color='#dbe5eb',lw=.7)
    ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(length=0,labelsize=10,labelcolor=MUTED)


def main():
    name='図5_スペクトル変化量と設問別の寄与'
    if any((PUB/f'{name}.{x}').exists() for x in ('png','pdf')):raise FileExistsError(name)
    d=HERE/'scoring_spectral_question_dependence'
    assoc=pd.read_csv(d/'設問ごとの順位相関.csv').query('method=="linear" and cohort=="全28名"').set_index('question')
    ab=pd.read_csv(d/'1問ずつ外したときの比較.csv').query('method=="linear" and scope=="LOPO"').set_index('omitted')
    questions=[f'q{i}' for i in range(1,7)]
    f=page('追加音声特徴の点検','スペクトル変化量による改善は、どの回答に支えられたか',
           '不正解率に応じた配点・28名。分類器はロジスティック回帰のまま。')
    line(f,.095,.717,'各設問のスペクトル変化量と筆記得点',14,INK,'bold')
    line(f,.553,.717,'1問ずつ集約から外した場合の正解人数',14,INK,'bold')
    a=f.add_axes([.102,.261,.368,.387]);b=f.add_axes([.562,.261,.385,.387]);skin(a);skin(b)
    k=np.arange(6);rho=assoc.loc[questions].rho.to_numpy()
    a.bar(k,rho,color=[TEAL if i==2 else BLUE for i in k],width=.58)
    a.axhline(0,color=MUTED,lw=.9)
    a.set(ylim=(-.68,.37),xticks=k,xticklabels=questions,ylabel='Spearman順位相関係数')
    for i,r in enumerate(rho):
        a.text(i,r+(.03 if r>0 else -.03),f'{r:+.2f}',ha='center',va='bottom' if r>0 else 'top',fontsize=9,color=INK)
    cases=['全6問',*questions];x=np.arange(7);t=ab.loc[cases]
    b.bar(x-.18,t.old,width=.34,label='従来',color=BLUE,alpha=.64)
    b.bar(x+.18,t.new,width=.34,label='スペクトル追加',color=TEAL)
    b.set(ylim=(0,29),yticks=[0,7,14,21,28],xticks=x,xticklabels=cases,ylabel='正解人数（28名中）')
    b.legend(frameon=False,loc='lower right',bbox_to_anchor=(1.01,1.01),ncol=2,fontsize=9,labelcolor=MUTED)
    for j,row in enumerate(t.itertuples()):
        for off,num in [(-.18,row.old),(.18,row.new)]:
            b.text(j+off,num+.45,str(num),ha='center',va='bottom',fontsize=8.4,color=INK)
    line(f,.05,.148,'右図のq1〜q6は、学習や一問ごとの推定は変えず、その設問だけを最終集約から除いた結果。',10.5,MUTED)
    line(f,.05,.092,'q3を外した場合、全体正解人数の差は消えた。特定の設問に左右される可能性がある。',11,TEAL,'bold')
    save(f,PUB,name)


if __name__=='__main__':main()
