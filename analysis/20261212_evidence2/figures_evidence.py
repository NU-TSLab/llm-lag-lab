"""Render static analysis figures from already generated participant-level tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import OUT, T, read, require
from lopo32_figures import plot_style

MODES=['text2','audio3','joint5']
TEXT={'text2':'テキスト2','audio3':'音声3','joint5':'統合5'}
COLOR={'text2':'#606b85','audio3':'#167f83','joint5':'#874b89'}
FEATURE={'onset':'発声待ち時間','run_mean':'平均連続発話時間','ratio':'内部発話割合'}

def save(f,n):
    with (OUT/'figures'/n).open('xb') as h:f.savefig(h,format='png',dpi=170)
    plt.close(f)

def variance_figure():
    a=read('speaker_variance.csv')
    fig,ax=plt.subplots(figsize=(8.4,4.6),layout='constrained')
    u=np.arange(3)
    for i,(m,name,c) in enumerate([('raw','回答の生値','#6c7891'),('relative_only','基準音声で相対差','#25958a'),('relative_current','相対差＋現行の設問中心化','#825988')]):
        s=a[a['mode']==m].set_index('feature').loc[list(FEATURE)]
        ax.bar(u+(i-1)*.21,s.icc,.2,label=name,color=c)
        ax.errorbar(u+(i-1)*.21,s.icc,yerr=[s.icc-s.icc_ci_low,s.icc_ci_high-s.icc],fmt='none',ecolor='#29343c',elinewidth=1,capsize=3)
    ax.axhline(0,color='#9c9ea6',lw=.8)
    ax.set(xticks=u,xticklabels=list(FEATURE.values()),ylabel='ICC(1,1)／推定した話者間分散の割合',title='補正後も、話者間のばらつきが一律には減らない')
    ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,-.20),ncol=3)
    save(fig,'speaker_variance_icc_readable.png')

def acoustics():
    variance_figure()
    z=read('formula_metrics.csv')
    order=['relative','delta','log_ratio','half_eps','double_eps','five_eps','winsor']
    labels=['現行相対差','単純差','対数比','ε×0.5','ε×2','ε×5','上下1%を制限']
    fig,ax=plt.subplots(figsize=(9.4,4.45),layout='constrained')
    for m in ('audio3','joint5'):
        g=z[z.method==m].set_index('formula')
        ax.plot(range(7),g.loc[order,'correct'],marker='o' if m=='audio3' else 's',color=COLOR[m],label=TEXT[m])
        ax.axhline(g.loc['no_baseline_reference','correct'],color=COLOR[m],ls='--',lw=1,alpha=.7,label=TEXT[m]+'：補正なしの既存対照')
    ax.set(xticks=range(7),xticklabels=labels,ylabel='正解人数／32名',title='基準音声との比較方法を変更しても、補正なしの対照を上回った',ylim=(12,27))
    ax.legend(frameon=False,ncol=2)
    save(fig,'baseline_formula_correct.png')

def score():
    d=read('continuous_score_predictions.csv').query('rule=="expected" and truth=="中"')
    z=d.query('model=="text2"').sort_values(['score','participant_id'])
    ids=z.participant_id.tolist()
    fig,ax=plt.subplots(figsize=(9.25,5.6),layout='constrained')
    ax.axvspan(36,56,color='#f4ebd9',zorder=0,alpha=.7)
    for k in [36,56]:ax.axvline(k,color='#9a8763',ls='--',lw=1)
    y=np.arange(len(z))
    ax.scatter(z.score,y,marker='|',s=200,c='#101a22',label='筆記実点',zorder=6)
    for i,m in enumerate(MODES):
        g=d[d.model==m].set_index('participant_id').loc[ids]
        ax.scatter(g.score_pred,y+(i-1)*.19,color=COLOR[m],marker=['o','s','D'][i],label=TEXT[m],s=45)
    ax.set(xlim=(32,62),yticks=y,yticklabels=[f'{p}（{s}点）' for p,s in zip(ids,z.score)],xlabel='学習側のクラス中央値から求めた期待得点',
           title='筆記で「中」の9名｜期待得点はどちら側に外れたか')
    ax.invert_yaxis(); ax.legend(frameon=False,ncol=4,loc='lower center',bbox_to_anchor=(.5,-.21))
    save(fig,'middle_expected_scores.png')

def questions():
    q=read('question_metrics.csv').query('subset=="all32"')
    fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    u=np.arange(6)
    for ax,(typ,title) in zip(axs,[('single','1問の回答だけで予測'),('omit','その1問を除外して5問で再学習')]):
        for i,m in enumerate(MODES):
            x=q[(q.analysis==typ)&(q.method==m)].sort_values('question_id')
            ax.bar(u+(i-1)*.24,x.correct,.22,color=COLOR[m],label=TEXT[m])
            if typ=='omit':
                ax.axhline({'text2':16,'audio3':25,'joint5':24}[m],color=COLOR[m],lw=1,ls='--')
        ax.set(xticks=u,xticklabels=[f'q{i}' for i in range(1,7)],title=title,ylim=(0,32),ylabel='正解人数／32名')
    axs[0].legend(frameon=False)
    fig.suptitle('設問ごとの判定力と、除外した場合の影響（右の点線：6問の現行成績）')
    save(fig,'question_ablation.png')

def content():
    path=OUT/'content_verified/tables/content_model_metrics.csv'
    z=pd.read_csv(path)
    z=z[z.scope=='legacy28_confirmed'].set_index('model')
    sel=['text2','similarity','keywords','content2','text2_content2','audio3','joint5','audio3_content2','joint5_content2']
    a=z.loc[sel]
    names=['従来テキスト2','意味類似度のみ','キーワードのみ','内容2特徴','テキスト2＋内容2','音声3','統合5','音声3＋内容2','統合5＋内容2']
    fig,ax=plt.subplots(figsize=(9.1,5.4),layout='constrained')
    u=np.arange(len(a));b=ax.barh(u,a.correct,color=['#6d7892']*5+['#167f83','#874b89','#167f83','#874b89'])
    ax.bar_label(b,labels=[f'{x}/28（中 {y}/9）' for x,y in zip(a.correct,a.mid_correct)],padding=4)
    ax.set(yticks=u,yticklabels=names,xlim=(0,32),xlabel='正解人数（旧28名を対象にしたLOPO）',
           title='回答の内容特徴を使ったモデルと音声モデルの比較')
    ax.invert_yaxis();save(fig,'content_legacy28.png')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stages',nargs='+',choices=['acoustics','variance_figure','score','questions','content']);a=p.parse_args()
    require();plot_style()
    for s in a.stages:globals()[s]()
