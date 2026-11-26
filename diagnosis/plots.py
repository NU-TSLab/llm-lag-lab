"""Small static figures for the diagnostic report; no additional fitted models."""
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plots(tables, output):
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Noto Sans CJK JP','DejaVu Sans']})
    m=pd.read_csv(tables/'metrics.csv')
    fig,ax=plt.subplots(2,3,figsize=(9,6.4),layout='constrained')
    for k, (z,ax1) in enumerate(zip(m[m.scope.isin(['lopo','old20_new8']) & m.model.isin(['text','audio','fusion'])].itertuples(),ax.flat)):
        a=np.array(ast.literal_eval(z.cm));n=a.sum(1,keepdims=True); pc=np.divide(a,n,out=np.zeros_like(a,dtype=float),where=n>0)
        im=ax1.imshow(pc,vmin=0,vmax=1,cmap='Blues')
        for i in range(3):
            for j in range(3):ax1.text(j,i,f'{a[i,j]}\n{pc[i,j]:.0%}' if n[i,0] else '—',ha='center',va='center',color=('white' if pc[i,j]>.58 else 'black'))
        ax1.set(xticks=range(3),yticks=range(3),xticklabels=['低','中','高'],yticklabels=['低','中','高'],xlabel='予測',ylabel='筆記ラベル',
                title=f'{"28名LOPO" if k<3 else "旧20→追加8"}：{dict(text="テキスト",audio="音声",fusion="統合")[z.model]} {z.correct}/{z.n}')
    fig.colorbar(im,ax=ax,shrink=.7,format=PercentFormatter(xmax=1),label='正解クラス内の割合')
    fig.savefig(output/'confusion_normalized.png',dpi=180);plt.close(fig)
    a=pd.read_csv(tables/'errors_by_condition.csv');a=a[(a.unit=='participant') & a.variable.isin(['duration_s','rms_dbfs','non_activity_fraction','level_contrast_db'])]
    fig,ax=plt.subplots(1,4,figsize=(10,3.4),sharey=True,layout='constrained')
    names=['回答時間','音量（RMS）','非活動割合','活動／低活動レベル差']
    for z,title,ax1 in zip(a.groupby('variable',sort=False),names,ax):
        _,b=z;b=b.assign(lower=b.bin.str.extract(r'([\-\d.]+)')[0].astype(float)).sort_values('lower');xx=range(len(b))
        ax1.bar(xx,b.rate,color='#206885');ax1.set(xticks=xx,xticklabels=['短／小','中','長／大'][:len(b)],ylim=(0,1),title=title)
        ax1.yaxis.set_major_formatter(PercentFormatter(1))
        for i,row in enumerate(b.itertuples()):ax1.text(i,row.rate+.025,f'{row.errors}/{row.n}',ha='center')
    ax[0].set_ylabel('統合モデルの誤分類率');fig.suptitle('28名LOPO：被験者平均値を三分位で区分')
    fig.savefig(output/'errors_by_condition.png',dpi=180);plt.close(fig)
    l=pd.read_csv(tables/'learning_curve_folds.csv');v=pd.read_csv(tables/'validation_curve_folds.csv')
    fig,ax=plt.subplots(1,3,figsize=(11,3.8),layout='constrained',sharey=True)
    for (z,name,x,title) , a1 in zip([(l,'fusion','n_train_people','学習曲線：統合'),(l,'mfcc','n_train_people','学習曲線：MFCC'),(v,'fusion','C','検証曲線：統合')],ax):
        zz=z[z.model==name].groupby(x)
        for k,y in enumerate(['train_accuracy','valid_accuracy']):
            s=zz[y].agg(['mean','std']);a1.plot(s.index,s['mean'],marker='o',label=['学習','評価'][k]);
            a1.fill_between(s.index,(s['mean']-s['std']).clip(0,1),(s['mean']+s['std']).clip(0,1),alpha=.12)
        a1.set(title=title,xlabel='学習話者数' if x!='C' else 'C（対数軸）',ylim=(0,1.03));a1.yaxis.set_major_formatter(PercentFormatter(1));a1.legend()
        if x=='C':a1.set_xscale('log')
    ax[0].set_ylabel('被験者単位の正解率');fig.suptitle('話者分離4分割（帯：分割・抽出間の標準偏差。信頼区間ではない）')
    fig.savefig(output/'learning_validation_curves.png',dpi=180);plt.close(fig)
