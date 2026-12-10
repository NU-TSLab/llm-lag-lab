"""Create presentation tables from the saved LOPO ground-truth class supports."""
import argparse
import os
from pathlib import Path

import pandas as pd

BASE=Path(__file__).resolve().parents[2]/'analysis/20261210_lopo32'
METHODS={'uniform':'均一4点','inverse':'正答率の逆数配点','linear':'不正解率で加点'}
CLASSES=dict(n_low='低',n_mid='中',n_high='高')


def counts(base):
    rows=[]
    for people,folder,scope in [(28,'matched_legacy28','strict28'),(32,'results','strict32')]:
        d=pd.read_csv(base/folder/'metrics.csv').query('scope==@scope and boundary=="natural" and subset=="all"')
        cm=pd.read_csv(base/folder/'confusion_matrices.csv').query('scope==@scope and boundary=="natural" and subset=="all"')
        for scoring,method in METHODS.items():
            g=d[d.scoring.eq(scoring)]
            assert len(g)>=3 and g.n.eq(people).all()
            z=g[list(CLASSES)].drop_duplicates()
            assert len(z)==1 and z.sum(axis=1).iloc[0]==people
            c=cm[(cm.scoring==scoring)&(cm['mode']=='text')].groupby('truth')['count'].sum()
            assert list(z.iloc[0])==[int(c[k]) for k in CLASSES.values()]
            rows.append(dict(participants=people,scoring=scoring,採点方式=method,**z.iloc[0].astype(int).to_dict()))
    return pd.DataFrame(rows)


def figure(data, panels, dest):
    from lopo32_figures import plot_style
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    plot_style()
    fig,ax=plt.subplots(figsize=(11.8 if len(panels)==2 else 8.1,4.5))
    ax.set_position([0.055,0.045,0.89,0.91]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_axis_off()
    sea='#123541'; muted='#4e6772'; grid='#d4dfe3'; pale=['#edf5fa','#fff7e9','#f2eef9'];ink=['#1f5977','#855616','#634d89']
    title='採点方式別の理解度ラベル人数'
    if len(panels)==1:title+=f'｜{panels[0]}名'
    ax.text(0,.95,title,ha='left',va='center',fontsize=23,fontweight='bold',color=sea)
    ax.text(0,.838,'境界：得点のまとまり　｜　筆記テストに基づく正解ラベル（予測人数ではない）',ha='left',va='center',fontsize=10.5,color=muted)

    ytop=.73; h=.122; xstart=.34 if len(panels)==2 else .49
    cwidth=(1-xstart)/(len(panels)*3); gap=.006
    ax.add_patch(Rectangle((0,ytop-2*h),xstart,2*h,facecolor='#f2f6f7',edgecolor=grid,linewidth=.9))
    ax.text(.022,ytop-h,'採点方式',va='center',fontweight='bold',fontsize=12,color=sea)
    for panel_i,n in enumerate(panels):
        x=xstart+panel_i*3*cwidth
        ax.add_patch(Rectangle((x,ytop-h),3*cwidth,h,facecolor='#244b5a',edgecolor='white',linewidth=1.0))
        ax.text(x+1.5*cwidth,ytop-h/2,f'{n}名LOPO',va='center',ha='center',fontweight='bold',fontsize=12,color='white')
        for j,k in enumerate(CLASSES.values()):
            xx=x+j*cwidth
            ax.add_patch(Rectangle((xx,ytop-2*h),cwidth,h,facecolor=pale[j],edgecolor=grid,linewidth=.9))
            ax.text(xx+cwidth/2,ytop-1.5*h,k,ha='center',va='center',fontsize=13,fontweight='bold',color=ink[j])

    for i,(key,name) in enumerate(METHODS.items()):
        y=ytop-(i+3)*h
        ax.add_patch(Rectangle((0,y),xstart,h,facecolor='#f8fafb' if i%2==0 else 'white',edgecolor=grid,linewidth=.9))
        ax.text(.022,y+h/2,name,va='center',fontsize=12.5,color=sea)
        for panel_i,n in enumerate(panels):
            z=data[(data.participants==n)&(data.scoring==key)].iloc[0]
            for j,k in enumerate(CLASSES):
                x=xstart+(panel_i*3+j)*cwidth
                ax.add_patch(Rectangle((x,y),cwidth,h,facecolor='white',edgecolor=grid,linewidth=.9))
                ax.text(x+cwidth/2,y+h/2,f'{int(z[k])}人',ha='center',va='center',fontsize=15,fontweight='bold',color=ink[j])
    ax.text(0,.055,'各回の学習データで配点・境界を決め、評価対象1名の筆記ラベルを集計。',ha='left',va='center',fontsize=10,color=muted)
    fig.savefig(dest,dpi=185,facecolor='white');plt.close(fig)


def main(base,out):
    data=counts(base);out.mkdir(parents=True,exist_ok=False)
    os.environ['MPLCONFIGDIR']=str(out.resolve()/'.matplotlib')
    data.to_csv(out/'class_counts_natural.csv',index=False,encoding='utf-8-sig')
    for panels, suffix in [((28,32),'28_vs_32'),((28,),'28'),((32,),'32')]:
        figure(data,panels,out/f'class_counts_natural_{suffix}.png')
    print(data.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',type=Path,default=BASE)
    parser.add_argument('--out',type=Path,default=BASE/'class_count_figures');a=parser.parse_args();main(a.base,a.out)
