#!/usr/bin/env python3
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT=Path(__file__).resolve().parent/'ver3_revised_figures';OUT.mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Noto Sans CJK JP'],'font.size':10,'svg.fonttype':'none'})
COL=['#66717A','#3D7EA6'];NAVY='#174A6E'
def save(fig,name):
 for ext in ('pdf','png','svg'):fig.savefig(OUT/f'{name}.{ext}',dpi=300 if ext=='png' else None,bbox_inches='tight',facecolor='white')
 plt.close(fig)
def accuracy():
 fig,ax=plt.subplots(figsize=(3.15,2.25));fig.subplots_adjust(left=.18,right=.96,bottom=.23,top=.96)
 names=['テキストのみ','テキスト＋音声'];vals=[50,75];b=ax.bar(names,vals,color=COL,width=.58)
 ax.set_ylim(0,100);ax.set_ylabel('Accuracy（%）');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
 for q,v in zip(b,vals):ax.text(q.get_x()+q.get_width()/2,v+2,f'{v}%',ha='center',weight='bold',fontsize=12)
 save(fig,'図1_被験者単位の推定精度_15条件評価')
def frequency():
 fig,ax=plt.subplots(figsize=(3.15,2.45));fig.subplots_adjust(left=.35,right=.91,bottom=.20,top=.97)
 names=['内部発話割合','回答開始潜時','連続発話時間','内部ポーズ率'];vals=[20,17,8,1];y=np.arange(4)
 ax.barh(y,vals,color=[NAVY,'#3D7EA6','#7FA9BF','#B7C9D3'],height=.62);ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlim(0,20);ax.set_xlabel('選択回数（全20回）');ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
 for i,v in enumerate(vals):ax.text(v+.25,i,f'{v}/20',va='center',weight='bold',fontsize=9)
 save(fig,'図2_音声特徴の選択回数_15条件評価')
def confusion():
 cms={'テキストのみ':[[4,1,2],[2,2,2],[2,1,4]],'テキスト＋音声':[[6,1,0],[0,4,2],[1,1,5]]};labs=['低','中','高']
 fig,axes=plt.subplots(1,2,figsize=(3.23,1.62));fig.subplots_adjust(left=.10,right=.99,bottom=.19,top=.87,wspace=.42)
 for ax,(title,cm) in zip(axes,cms.items()):
  cm=np.array(cm);ax.imshow(cm,cmap='Blues',vmin=0,vmax=6);ax.set_title(title,fontsize=7,weight='bold',pad=3);ax.set_xlabel('推定ラベル',fontsize=6.5,labelpad=2);ax.set_ylabel('正解ラベル',fontsize=6.5,labelpad=2);ax.set_xticks(range(3),labs);ax.set_yticks(range(3),labs);ax.tick_params(length=0,labelsize=7,pad=1)
  for i in range(3):
   for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=11,weight='bold',color='white' if cm[i,j]>3 else '#172B3A')
  for s in ax.spines.values():s.set_visible(False)
 save(fig,'混合行列_15条件評価_Overleaf1カラム用')
if __name__=='__main__':accuracy();frequency();confusion();print(OUT)
