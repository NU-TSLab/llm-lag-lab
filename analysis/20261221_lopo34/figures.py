"""Static report charts; labels and fonts suitable for a Japanese progress report."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from prepare import HERE

T=HERE/'tables'
F=HERE/'figures'
MODES=['text','audio3','fusion80']
LABELS=['低','中','高']
NAMES={'text':'先行テキスト','audio3':'音声3特徴','fusion80':'後段融合（音声80%）'}
COLORS=['#7d8da1','#13877d','#72569b']
INK='#162b3c'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','pdf.fonttype':42,'text.color':INK,
                     'axes.labelcolor':INK,'axes.titlecolor':INK,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.axisbelow':True})


def export(f,name):
    for fmt in ('png','pdf'):
        f.savefig(F/f'{name}.{fmt}',dpi=280,facecolor='white')
    plt.close(f)


def cm():
    f,axes=plt.subplots(2,3,figsize=(10.5,7.8))
    f.subplots_adjust(left=.105,right=.97,bottom=.11,top=.82,wspace=.36,hspace=.47)
    f.text(.073,.943,'口頭回答から筆記得点帯を推定した結果',fontsize=21,weight='bold')
    f.text(.075,.895,'斜めのマスが正解。色は正解クラスごとの割合、マス内の数字は人数。',fontsize=11,color='#4c6374')
    z=pd.read_csv(T/'confusion.csv')
    for row,(scope,title) in enumerate([('LOPO32','従来32名'),('LOPO34','拡張34名')]):
        for col,mode in enumerate(MODES):
            ax=axes[row,col]
            mat=z[(z.scope==scope)&(z.model==mode)].set_index(['truth','pred']).loc[
                pd.MultiIndex.from_product([LABELS,LABELS]),'count'].to_numpy().reshape(3,3)
            ratio=mat/np.maximum(mat.sum(1)[:,None],1)
            ax.imshow(ratio,cmap='Blues',vmin=0,vmax=1)
            for i,j in np.ndindex(3,3):
                ax.text(j,i,f'{mat[i,j]}',ha='center',va='center',fontsize=15,
                        color='white' if ratio[i,j]>.58 else INK,weight='bold' if i==j else 'normal')
            ax.set(xticks=range(3),yticks=range(3),xticklabels=LABELS,yticklabels=LABELS)
            ax.tick_params(length=0)
            ax.set_title(f'{NAMES[mode]}\n{title}：{mat.trace()}/{mat.sum()}名正解',fontsize=11,pad=8)
            ax.set_xlabel('モデルの予測',fontsize=10)
            if col==0: ax.set_ylabel('筆記の正解',fontsize=10)
            for s in ax.spines.values():s.set_visible(False)
    export(f,'01_32名と34名_混同行列')


def new_cases():
    f,axes=plt.subplots(1,2,figsize=(10.6,4.2),sharey=True)
    f.subplots_adjust(left=.22,right=.97,bottom=.17,top=.73,wspace=.42)
    f.text(.075,.92,'新規2名｜従来32名で学習した場合',fontsize=20,weight='bold')
    f.text(.077,.84,'各方式のクラス別スコア。両名とも筆記ラベルは「低」。',color='#4c6374',fontsize=11)
    data=pd.read_csv(T/'predictions.csv').query("scope=='32_to_2'").set_index(['participant_id','model'])
    classes=['#157e75','#d8a956','#8f76b4']
    for ax,pid in zip(axes,['P033','P034']):
        rows=data.loc[pid].loc[MODES]
        x0=np.zeros(3)
        for k,color in enumerate(classes):
            vals=rows[['p_low','p_mid','p_high'][k]].to_numpy()
            ax.barh(range(3),vals*100,left=x0*100,height=.55,color=color)
            for y,(a,v) in enumerate(zip(x0,vals)):
                if v>=.13: ax.text((a+v/2)*100,y,f'{v:.0%}',ha='center',va='center',color='white' if k!=1 else INK,fontsize=9)
            x0+=vals
        ax.set(yticks=range(3),yticklabels=[NAMES[k] for k in MODES],xlim=(0,100),xlabel='クラス別スコア（%）')
        ax.invert_yaxis()
        ax.set_title(f'{pid}：筆記{rows.score.iloc[0]}点',fontsize=13)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y',length=0)
    f.legend([Line2D([],[],marker='s',ls='',color=x) for x in classes],LABELS,
             loc='lower center',bbox_to_anchor=(.56,-.015),ncol=3,frameon=False)
    export(f,'02_新規2名_予測スコア')


def score_features():
    f,axes=plt.subplots(1,3,figsize=(11,4.2))
    f.subplots_adjust(left=.087,right=.978,bottom=.19,top=.72,wspace=.37)
    f.text(.065,.935,'筆記得点と補正後の音声特徴',fontsize=20,weight='bold')
    f.text(.067,.848,'1点は被験者1名（6回答の平均）。新規2名は橙色。横軸の破線は筆記ラベルの境界。',fontsize=10.5,color='#4c6374')
    data=pd.read_csv(T/'features_by_person.csv')
    r=pd.read_csv(T/'score_feature_correlation.csv').query("scope=='LOPO34'").set_index('feature')
    new=data.cohort.eq('added2')
    for ax,k,name in zip(axes,'TLR',['発声待ち時間','平均連続発話時間','内部発話割合']):
        col='corrected_'+k
        for b,sty,colr in [(~new,'o','#31778b'),(new,'D','#c56a2a')]:
            ax.scatter(data.score[b],data[col][b],marker=sty,s=26 if sty=='o' else 48,c=colr,alpha=.82,zorder=3)
        for x in (36,56):ax.axvline(x,color='#c2ccd4',ls='--',lw=.9)
        for _,row in data[new].iterrows():
            ax.annotate(row.id,(row.score,row[col]),xytext=(4,5 if row.id=='P034' else -11),
                        textcoords='offset points',fontsize=7.5,color='#a24c1c')
        ax.set(title=f'{name}  ρ={r.loc[col,"rho"]:+.2f}',xlabel='筆記得点（点）',ylabel='補正値',xlim=(0,100))
        ax.grid(axis='y',color='#e4ebef')
    export(f,'03_筆記得点と音声特徴')


def evidence():
    z=pd.read_csv(T/'search_metrics.csv')
    base=pd.read_csv(T/'metrics.csv').query("scope=='LOPO34'").set_index('model')
    comp=z[z.scope.isin(['TLR','LR','TR','TL'])].set_index(['model','scope'])
    f,axes=plt.subplots(1,2,figsize=(10.8,4.6))
    f.subplots_adjust(left=.235,right=.97,bottom=.15,top=.73,wspace=.63)
    f.text(.075,.924,'音声特徴を一つ外すと、正解数はどう変わるか',fontsize=19,weight='bold')
    f.text(.077,.84,'34名LOPO。同じ分割で、特徴を除いた状態からモデルを学習し直した。',color='#4c6374',fontsize=11)
    labs=['3特徴すべて','発声待ち時間なし','平均連続発話時間なし','内部発話割合なし']
    for j,(ax,mode,color) in enumerate(zip(axes,MODES[1:],COLORS[1:])):
        val=[comp.loc[mode,k].correct for k in ['TLR','LR','TR','TL']]
        ax.barh(range(4),val,color=[color]+['#a5b9c6']*3,height=.57)
        ax.axvline(base.loc['text','correct'],ls='--',lw=1.2,color='#777d86',zorder=1)
        for i,v in enumerate(val):ax.text(v+.45,i,str(int(v)),va='center',fontsize=11,weight='bold')
        ax.set(xlim=(0,36),yticks=range(4),yticklabels=labs if j==0 else [],
               title=NAMES[mode],xlabel='正解人数（34名中）')
        ax.invert_yaxis();ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False)
        ax.grid(axis='x',color='#e4ebef')
    f.text(.61,.025,'破線：先行テキストの正解人数',fontsize=9,color='#4c6374')
    export(f,'04_音声特徴の除外比較')


if __name__=='__main__':
    cm()
    new_cases()
    score_features()
    evidence()
