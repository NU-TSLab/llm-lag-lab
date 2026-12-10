"""Charts for saved 32-person participant-LOPO output (no model fitting)."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib import font_manager
import numpy as np


SCORING={'uniform':'均一4点','inverse':'正答率の逆数配点','linear':'不正解率で加点'}
METHODS={'text':'テキストのみ','audio':'音声のみ','early':'特徴量統合','late':'確率融合50:50'}
BOUND={'natural':'得点のまとまり','tertile':'三分位'}
LAB=['低','中','高']; COLORS=['#4193bb','#d8a650','#7764a3']


def plot_style():
    if any(f.name=='Noto Sans CJK JP' for f in font_manager.fontManager.ttflist):
        plt.rcParams['font.family']='Noto Sans CJK JP'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})


def confusion_figures(folder, stats, cm, boundaries=BOUND, subtitle=None, footer=None, scope='strict32', people_n=32):
    plot_style()
    methods=[(m,METHODS[m]) for m in ('text','audio','early')]
    for b, title in boundaries.items():
        filt='scope==@scope and boundary==@b'
        sm=stats.query(f'{filt} and subset=="all"');mc=cm.query(f'{filt} and subset=="all"')
        fig,axs=plt.subplots(3,len(methods),figsize=(11.3,9.2));fig.subplots_adjust(left=.14,right=.96,top=.84,bottom=.11,hspace=.63,wspace=.44)
        fig.suptitle(f'{people_n}名の混同行列｜境界：{title}',fontsize=21,fontweight='bold',x=.06,ha='left',y=.97)
        fig.text(.06,.915,subtitle or f'1人ずつ評価用に外し、残る{people_n-1}名で配点・境界・分類器を決定。色は正解クラス内の比率、数字は人数。',fontsize=11)
        for i,(s,sn) in enumerate(SCORING.items()):
            for j,(m,mn) in enumerate(methods):
                ax=axs[i,j]; c=mc.query('scoring==@s and mode==@m'); g=sm.query('scoring==@s and mode==@m').iloc[0]
                a=c['count'].to_numpy().reshape(3,3); frac=c.row_fraction.to_numpy().reshape(3,3)
                ax.imshow(frac,vmin=0,vmax=1,cmap='Blues');ax.spines[:].set_visible(False)
                for y,x in np.ndindex(3,3):ax.text(x,y,str(a[y,x]),ha='center',va='center',fontsize=14,
                        color='white' if frac[y,x]>.60 else '#193445',weight='bold' if x==y else 'normal')
                ax.set(xticks=range(3),yticks=range(3),xticklabels=LAB,yticklabels=LAB if j==0 else [])
                ax.tick_params(length=0)
                if i==0:ax.set_title(mn,fontsize=13,fontweight='bold',pad=9)
                if j==0:ax.set_ylabel(sn,fontsize=11,fontweight='bold',labelpad=8)
                ax.text(.5,-.24,f'{g.correct}/{g.n}名（{g.accuracy:.1%}）・Macro-F1 {g.macro_f1:.2f}',transform=ax.transAxes,ha='center',fontsize=9)
        fig.text(.55,.038,footer or '横：予測したクラス　　縦：筆記から作った正解クラス',ha='center',fontsize=11)
        fig.savefig(folder/f'confusion_{b}.png',dpi=175,facecolor='white');plt.close(fig)


def figures(out, pp, stats, cm):
    folder=Path(out)/'figures';folder.mkdir(exist_ok=False)
    confusion_figures(folder,stats,cm)
    probability_figures(folder,pp)


def probability_figures(folder, pp, boundaries=BOUND, scope='strict32'):
    plot_style()
    for b,title in boundaries.items():
        sel=pp.query('scope==@scope and boundary==@b')
        methods=[(m,mn) for m,mn in METHODS.items() if m in set(sel['mode']) and (b!='natural' or m!='late')]
        width=13.4 if len(methods)==3 else 17
        n=sel.participant_id.nunique(); n_new=sel.loc[sel.cohort.eq('added4'),'participant_id'].nunique()
        assert n>0 and len(methods)>=3
        key_text='ID横の低・中・高は各人を外した回の正解ラベル。×は誤推定。'
        if n_new: key_text+=f' 下部の色付き帯は新規{n_new}名。'
        for s,sn in SCORING.items():
            fig,axs=plt.subplots(1,len(methods),figsize=(width,12),sharey=True);fig.subplots_adjust(left=.14,right=.985,top=.87,bottom=.10,wspace=.10)
            fig.suptitle(f'{n}名のクラス確率｜{sn} × {title}',fontsize=22,fontweight='bold',ha='left',x=.05,y=.965)
            fig.text(.05,.922,key_text,fontsize=11)
            for j,(m,mn) in enumerate(methods):
                ax=axs[j]; z=sel.query('scoring==@s and mode==@m').sort_values('participant_id').reset_index(drop=True)
                assert len(z)==n and z.participant_id.is_unique
                places=np.arange(n)
                if n_new:
                    assert z.cohort.eq('added4').tolist()==[False]*(n-n_new)+[True]*n_new
                    ax.axhspan(n-n_new-.45,n-.5,color='#f3eef8',zorder=0)
                left=np.zeros(len(z))
                for col,t in zip(['p_low','p_mid','p_high'],COLORS):
                    x=z[col].to_numpy();ax.barh(places,100*x,left=100*left,height=.78,color=t,edgecolor='white',linewidth=.15);left+=x
                for k,correct in enumerate(z.correct):
                    if not correct:ax.text(105,k,'×',ha='center',va='center',size=12,color='#aa2247',weight='bold')
                ax.set_xlim(0,110);ax.set_xticks([0,25,50,75,100]);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
                ax.set_title(mn,fontsize=13,weight='bold');ax.set_xlabel('予測確率（%）');ax.tick_params(axis='y',length=0)
                if j==0:
                    ax.set_yticks(places,[f'{pid} ｜ {y}' for pid,y in zip(z.participant_id,z.truth)]);ax.set_ylim(n-.3,-.55)
                else:ax.tick_params(labelleft=False)
            fig.legend(handles=[Patch(facecolor=c,label=f'{y}の予測確率') for c,y in zip(COLORS,LAB)],
                       loc='lower center',bbox_to_anchor=(.54,.022),ncol=3,frameon=False,fontsize=11)
            fig.savefig(folder/f'probabilities_{b}_{s}.png',dpi=155,facecolor='white');plt.close(fig)


if __name__=='__main__':
    import argparse
    import pandas as pd

    parser=argparse.ArgumentParser(description='Redraw either confusion matrices or natural-boundary probability figures.')
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--only',choices=['confusion','natural-probabilities'],default='confusion')
    parser.add_argument('--probability-scope',choices=['strict28','strict32'],default='strict32')
    args=parser.parse_args();results=args.results
    if args.only=='natural-probabilities':
        probability_figures(results/'figures',pd.read_csv(results/'participant_probabilities.csv'),{'natural':BOUND['natural']},scope=args.probability_scope)
    else:
        confusion_figures(results/'figures', pd.read_csv(results/'metrics.csv'),
                          pd.read_csv(results/'confusion_matrices.csv'))
