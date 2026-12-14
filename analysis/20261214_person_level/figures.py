"""Static figures from the already validated, fixed tables."""
from person import OUT, read, require, np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.facecolor':'white','axes.unicode_minus':False})
P=OUT/'figures'
NAMES={'text2':'テキスト2','audio3':'音声3','joint5':'統合5'}
COLOR={'text2':'#78529f','audio3':'#007d83','joint5':'#b74f23'}
F={'onset':'発声待ち時間','run_mean':'平均連続発話時間','ratio':'内部発話割合'}

def save(f,name):
    with (P/name).open('xb') as b:f.savefig(b,format='png',dpi=180,bbox_inches='tight',pad_inches=.19)
    plt.close(f)

def counts(size):
    d=read('answer_count_summary.csv').query('cohort_size==@size')
    fig,axs=plt.subplots(1,2,figsize=(11.4,4.5),layout='constrained')
    fig.suptitle(f'評価に使う回答を増やすと、どこまで判定できるか｜{size}名LOPO',fontweight='bold')
    for ax,stem,label in zip(axs,['correct','mae'],[f'正解人数（最大{size}名）','期待得点の平均絶対誤差（点）']):
        for m,h in d.groupby('model',sort=False):
            x=h.k.to_numpy()
            ax.fill_between(x,h[f'{stem}_low'].to_numpy(),h[f'{stem}_high'].to_numpy(),alpha=.12,color=COLOR[m])
            ax.plot(x,h[f'mean_{stem}'],marker='o',lw=2.2,label=NAMES[m],color=COLOR[m])
        ax.set(xlabel='評価に使う回答数／人',ylabel=label,xticks=range(1,7))
        ax.grid(axis='y',alpha=.2)
    axs[0].legend(loc='upper left',frameon=False,ncols=3,fontsize=9)
    fig.supxlabel('各回答数で500回抽選。線＝平均、帯＝抽選による中央95%範囲（母集団の信頼区間ではない）',fontsize=9)
    save(fig,f'answer_count_{size}.png')

def conditions():
    d=read('conditions_metrics.csv').query('cohort_size==28')
    f,ax=plt.subplots(figsize=(9.6,4.7),layout='constrained')
    for i,(k,g) in enumerate(d.groupby('model',sort=False)):
        pos=np.arange(3)+(i-1)*.23
        ax.bar(pos,g.correct,width=.21,color=COLOR[k],label=NAMES[k])
        for u,v in zip(pos,g.correct):ax.text(u,v+.35,str(v),ha='center',fontsize=11)
    ax.axhline(12,color='#757575',lw=1,ls='--',label='多数派の「低」だけ：12名')
    ax.set_xticks(range(3),['現行：各回答の値','人平均：6回答を同じ値に','人内の差：各回答−人平均'])
    ax.set(ylabel='正解人数（28名中）',ylim=(0,29),title='音声の6回答平均だけで、現行に近い正解数')
    ax.grid(axis='y',alpha=.18);ax.legend(loc='upper right',frameon=False,ncols=2,fontsize=9)
    save(f,'person_conditions_28.png')

def powerplot():
    d=read('within_power_grid.csv'); obs=read('within_power_summary.csv').set_index('feature')
    c=['#007d83','#b74f23','#78529f']
    f,(ax,b)=plt.subplots(1,2,figsize=(11.5,4.4),layout='constrained',gridspec_kw={'width_ratios':[1.1,1]})
    for i,(feature,lab) in enumerate(F.items()):
        g=d[d.feature.eq(feature)];r=obs.loc[feature]
        ax.plot(g.effect_sd_per_25pp,g.power_min,lw=2,color=c[i],label=lab)
        ax.scatter(r.mde80_per_25pp,.8,color=c[i],s=25,zorder=5)
        b.plot([r.observed_lo_per_25pp,r.observed_hi_per_25pp],[i,i],color=c[i],lw=2,marker='|')
        b.scatter(r.estimated_sd_per_25pp,i,color=c[i],s=38,zorder=5)
    ax.axhline(.8,ls='--',color='#555',lw=1);ax.set(xlim=(0,.33),ylim=(0,1.02),xlabel='仮定した効果の絶対値（SD／正答率 +25ポイント）',
        ylabel='検出率（3特徴BH補正後、方向の低い方）',title='80%検出に必要な効果')
    ax.legend(loc='lower right',frameon=False,fontsize=9)
    b.axvline(0,ls='--',color='#666',lw=1);b.set(xlim=(-.21,.08),ylim=(2.65,-.65),xlabel='推定効果（SD／正答率 +25ポイント）',title='既存データの推定値と95%区間')
    b.set_yticks(range(3),list(F.values()))
    f.suptitle('同じ人の中で見た「設問別の筆記正答率」と音声｜28名 × 5テーマ')
    save(f,'within_power_and_intervals.png')

if __name__=='__main__':
    require()
    for n in (28,32):counts(n)
    conditions();powerplot()
