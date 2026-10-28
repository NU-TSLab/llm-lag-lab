"""Three matched participant-LOPO confusion matrices, exact CSV values."""
from pathlib import Path
import ast
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family']=font.get_name()
plt.rcParams['pdf.fonttype']=42
text=pd.read_csv(ROOT/'20261028/measurement_benefit/metrics.csv')
audio=pd.read_csv(OUT/'primary_candidate_cross_evaluation.csv')
rows=[text[(text.condition=='gap_0.15')&(text.evaluation=='all28_LOPO')&(text['mode']=='text')].iloc[0]]
rows += [audio[(audio.evaluation=='all28_LOPO')&(audio['mode']==mode)].iloc[0] for mode in ['audio','fusion']]
titles=['テキストのみ','音声のみ','テキスト＋音声']
fig,axes=plt.subplots(1,3,figsize=(12,4.6))
fig.subplots_adjust(left=.055,right=.92,bottom=.25,top=.84,wspace=.35)
for ax,row,title in zip(axes,rows,titles):
    cm=np.array(ast.literal_eval(row['cm']))
    assert cm.sum()==28 and list(cm.sum(1))==[12,9,7]
    assert np.trace(cm)==row['correct']
    im=ax.imshow(cm,cmap='Blues',vmin=0,vmax=12)
    ax.set_xticks(range(3),['低','中','高'],fontsize=13)
    ax.set_yticks(range(3),['低','中','高'],fontsize=13)
    ax.set_xlabel('推定ラベル',fontsize=12)
    ax.set_ylabel('正解ラベル',fontsize=12)
    ax.set_title(f'{title}\nAccuracy {row.accuracy:.1%}（{int(row.correct)}/28名）',fontsize=14,pad=12)
    for i in range(3):
        for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=23,fontweight='bold',color='white' if cm[i,j]>=7 else '#172235')
    ax.set_xticks(np.arange(-.5,3,1),minor=True);ax.set_yticks(np.arange(-.5,3,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='minor',bottom=False,left=False)
cax=fig.add_axes([.94,.29,.015,.49]);fig.colorbar(im,cax=cax,label='人数',ticks=[0,3,6,9,12])
fig.text(.5,.105,'28名・被験者単位LOPO／縦：正解、横：推定／対角線が正解人数',ha='center',fontsize=11)
fig.text(.5,.048,'音声2手法は同じ検出設定。統合モデルの全28名成績から設定を選んだ探索結果であり、独立評価ではありません。',ha='center',fontsize=9,color='#444444')
for ext in ['png','pdf']:
    fig.savefig(OUT/f'混同行列_28名LOPO_3手法比較.{ext}',dpi=250,facecolor='white',bbox_inches='tight')
plt.close(fig)
print(OUT/'混同行列_28名LOPO_3手法比較.png')
