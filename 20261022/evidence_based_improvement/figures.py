"""固定比較の被験者単位結果を図示。"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
OUT=HERE/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.unicode_minus':False})

def save(name):
    plt.tight_layout();plt.savefig(OUT/name,dpi=220,bbox_inches='tight');plt.savefig(OUT/name.replace('.png','.pdf'),bbox_inches='tight');plt.close()

def main():
    d=pd.read_csv(HERE/'metrics.csv')
    keep=['text','audio','early','late_equal','late_selected','selective','participant_first']
    names=['テキスト','音声','特徴統合','確率融合50:50','確率融合・学習側選択','選択的融合','6回答の特徴を先に集約']
    fig,ax=plt.subplots(figsize=(9.1,4.5))
    x=np.arange(len(keep));w=.35
    for ev,dx,color,label in [('old20_LOPO',-w/2,'#5383b5','旧20名LOPO'),
                               ('old20_train_new8_test',w/2,'#d28b32','旧20名学習→追加8名')]:
        g=d[d.evaluation.eq(ev)].set_index('method').reindex(keep)
        ax.bar(x+dx,g.accuracy,width=w,color=color,label=label)
        for i,v in enumerate(g.correct):ax.text(x[i]+dx,g.accuracy.iloc[i]+.015,f'{v}/{20 if ev=="old20_LOPO" else 8}',ha='center',fontsize=8)
    ax.set(xticks=x,xticklabels=names,ylim=(0,1),ylabel='被験者単位Accuracy',
           title='旧20名のみで学習・条件選択した比較')
    ax.tick_params(axis='x',labelrotation=28);ax.legend(loc='upper left')
    save('固定比較_被験者精度.png')
    p=pd.read_csv(HERE/'paired_changes_vs_text.csv');p=p[p.evaluation=='old20_train_new8_test'].set_index('method').reindex(keep[1:])
    fig,ax=plt.subplots(figsize=(7,3.7));y=np.arange(len(p));ax.barh(y-.17,p.improved,height=.32,color='#1b9e77',label='テキスト誤→正')
    ax.barh(y+.17,-p.worsened,height=.32,color='#d95f02',label='テキスト正→誤')
    ax.set(yticks=y,yticklabels=names[1:],xticks=np.arange(-3,4),xlabel='変化した参加者数',
           title='追加8名：音声の追加による改善・悪化')
    ax.axvline(0,color='black',lw=.6);ax.legend();save('追加8名_改善と悪化.png')

if __name__=='__main__':main()
