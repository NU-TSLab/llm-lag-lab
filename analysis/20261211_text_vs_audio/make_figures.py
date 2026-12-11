"""Static scientific plots, rendering only precomputed diagnostics."""
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from run_primary import HERE,COL,LABEL,read,require
from run_evidence import FEATURE_JA
from lopo32_figures import plot_style

COLORS=['#257b9f','#aa6d1f','#7554ac']
DISPLAY={'text2':'テキストのみ','audio3':'音声3特徴','joint5':'特徴量統合5',
         'late_equal':'後段融合・等重み','late_inner':'後段融合・学習側で調整'}

def save(fig,name):
    with (HERE/'figures'/name).open('xb') as f:fig.savefig(f,format='png',dpi=170)
    plt.close(fig)

def scatter():
    z=read('feature_means32.csv').set_index('participant_id')
    p=read('fixed32_predictions.csv');p['correct']=p.pred==p.truth
    c=p.pivot(index='participant_id',columns='model',values='correct').loc[z.index]
    categorical={(True,True):('o','両方正解'),(False,True):('^','音声のみ正解'),(True,False):('s','テキストのみ正解'),(False,False):('X','両方誤り')}
    cat=[(r.text2,r.audio3) for r in c.itertuples()]
    z['type']=cat
    for a,b in combinations(['onset','run_mean','ratio'],2):
        fig,ax=plt.subplots(figsize=(8.9,5.3),layout='constrained')
        for key,(marker,_) in categorical.items():
            for lab,co in zip(LABEL,COLORS):
                s=z[(z.truth==lab)&z['type'].map(lambda x:x==key)]
                ax.scatter(s[a],s[b],marker=marker,s=79 if marker=='^' else 61,c=co,edgecolor='white',linewidth=.6)
                for pid,r in s.iterrows():
                    if key==(True,False):
                        ax.annotate(pid,(r[a],r[b]),xytext=(6,6),textcoords='offset points',fontsize=9)
        ax.axhline(0,color='#aab1bb',lw=.7,zorder=0);ax.axvline(0,color='#aab1bb',lw=.7,zorder=0)
        ax.set(xlabel=FEATURE_JA[a]+'｜補正後の6回答平均',ylabel=FEATURE_JA[b]+'｜補正後の6回答平均',
               title='音声特徴で見た32名｜色：筆記ラベル　形：テキストと音声の正誤')
        ax.legend(handles=[Line2D([0],[0],color=co,lw=0,marker='o',label=lab) for lab,co in zip(LABEL,COLORS)]+
                  [Line2D([0],[0],color='#313b49',lw=0,marker=m,label=name) for m,name in categorical.values()],
                  ncol=3,loc='upper center',bbox_to_anchor=(.5,-.15),frameon=False)
        save(fig,f'scatter_{a}_{b}.png')

def cm():
    z=read('confusion_matrices.csv').query('scope=="all32"')
    fig,axes=plt.subplots(1,3,figsize=(10.5,4.0),layout='constrained')
    for ax,m in zip(axes,COL):
        c=z[z.model==m].pivot(index='truth',columns='pred',values='n').loc[LABEL,LABEL].to_numpy()
        ax.imshow(c/c.sum(1)[:,None],vmin=0,vmax=1,cmap='Blues')
        for i,j in np.ndindex(c.shape):
            ax.text(j,i,str(c[i,j]),ha='center',va='center',fontsize=16,color=('white' if c[i,j]/c[i].sum()>.61 else '#182638'))
        ax.set(xticks=range(3),yticks=range(3),xticklabels=LABEL,yticklabels=LABEL,xlabel='モデルの予測',title=DISPLAY[m])
    axes[0].set_ylabel('筆記得点での正解')
    fig.suptitle('32名の被験者単位LOPO：混同行列（数字は人数、濃さは行内の割合）')
    save(fig,'confusion_32.png')

def robust():
    a=read('vad243_shared_reference.csv').query('valid_current')
    t=a.text_correct.iloc[0]
    t0=a.ref_correct.value_counts();t1=a.joint_correct.value_counts()
    xs=np.arange(min(t,t0.index.min(),t1.index.min()),max(t0.index.max(),t1.index.max())+1)
    fig,ax=plt.subplots(figsize=(8.8,4.2),layout='constrained')
    ax.bar(xs-.2,t0.reindex(xs,fill_value=0),.38,color='#258781',label=DISPLAY['audio3'])
    ax.bar(xs+.2,t1.reindex(xs,fill_value=0),.38,color='#445da1',label=DISPLAY['joint5'])
    ax.axvline(t,color='#9b473a',ls='--',label=f'テキストのみ {t}/32（固定）')
    ax.set(xticks=xs,xlabel='32名LOPOで正解した人数',ylabel='VAD設定数',title='同じ243通りの検出設定で、テキスト基準を上回るか')
    ax.legend(frameon=False)
    save(fig,'vad243_vs_text.png')

def paired():
    z=read('paired_tests.csv')
    z=z[z.scope.isin(['all32','prior28_subset','added4_subset','old20_train_new8'])]
    fig,ax=plt.subplots(figsize=(9.7,6.9),layout='constrained')
    group={'all32':'32名LOPO全体','prior28_subset':'同LOPO・うち旧28名','added4_subset':'同LOPO・うち新規4名','old20_train_new8':'旧20名学習 → 追加8名'}
    names=[]
    for i,r in enumerate(z.itertuples()):
        co=['#258781','#445da1','#b07547'][i%3]; x=r.accuracy_difference*100
        ax.errorbar(x,i,xerr=[[x-r.ci_low*100],[r.ci_high*100-x]],fmt='o',c=co,elinewidth=1.6,capsize=3)
        names.append(f"{group[r.scope]}｜{DISPLAY[r.proposal]}－{DISPLAY[r.reference]}")
    ax.axvline(0,color='#30445d',ls='--',lw=1)
    ax.set(yticks=np.arange(len(names)),yticklabels=names,xlabel='正解率差（ポイント）：点と対応付き95%ブートストラップ区間',
           title='同じ人で見た正誤差｜被験者単位・探索的')
    ax.invert_yaxis()
    save(fig,'paired_accuracy_intervals.png')

def middle():
    z=read('middle_all_answer_predictions.csv')
    ids=sorted(z.participant_id.unique())
    cmap=ListedColormap(COLORS); norm=BoundaryNorm([-.5,.5,1.5,2.5],3)
    fig,axes=plt.subplots(1,3,figsize=(12.4,5.15),layout='constrained',sharey=True)
    for ax,m in zip(axes,COL):
        g=z[z.model==m].set_index(['participant_id','question_id']).sort_index()
        c=g.pred.to_numpy().reshape(9,6)
        ax.imshow(c,cmap=cmap,norm=norm,aspect='auto')
        for i,j in np.ndindex(c.shape):
            ax.text(j,i,LABEL[c[i,j]],color='white',ha='center',va='center')
        ax.set(xticks=np.arange(6),xticklabels=[f'q{i}' for i in range(1,7)],yticks=np.arange(9),yticklabels=ids,title=DISPLAY[m])
    fig.suptitle('筆記ラベル「中」9名：各回答に対するモデルの予測（口頭回答の正解ではない）')
    save(fig,'middle_answer_predictions.png')

if __name__=='__main__':
    require();plot_style()
    for f in [scatter,cm,robust,paired,middle]:f()
