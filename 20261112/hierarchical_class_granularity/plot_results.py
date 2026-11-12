from experiment import *
os.environ['MPLCONFIGDIR']=str(OUT/'runtime_cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none',
                     'axes.spines.top':False,'axes.spines.right':False})


def pick(m,**kwargs):
    z=m
    for k,v in kwargs.items():z=z[z[k]==v]
    assert len(z)==1,(kwargs,len(z))
    return z.iloc[0]


def save(fig,name,note,h_pad=2.):
    fig.text(.5,.012,note,ha='center',va='bottom',fontsize=9)
    fig.tight_layout(rect=(0,.065,1,.95),h_pad=h_pad)
    for ext in ['png','pdf','svg']:fig.savefig(new_path(f'figures/final/{name}.{ext}'),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def main():
    m=pd.read_csv(OUT/'analysis/metrics.csv');p=pd.read_csv(OUT/'analysis/all_predictions.csv')
    colors=['#9faeb6','#65a6b8','#216789'];scopes=['all28_LOPO','old20_to_new8']
    fig,axes=plt.subplots(3,2,figsize=(10.6,10.3))
    for row,(family,label) in enumerate([('text','テキストのみ'),('audio','音声のみ'),('fusion','テキスト＋音声')]):
        for col,(scope,title) in enumerate(zip(scopes,['全28名LOPO','旧20名→追加8名'])):
            ax=axes[row,col]
            for j,spec in enumerate(MAIN):
                r=pick(m,scope=scope,family=family,model='nominal',spec=spec,stage='fixed')
                ax.bar(j,100*r.accuracy,color=colors[j],width=.58);ax.text(j,100*r.accuracy+2,f'{int(r.correct)}/{int(r.n)}名',ha='center')
            ax.set_ylim(0,105);ax.set_yticks([0,25,50,75,100]);ax.set_xticks(range(3),['3分類学習','4分類学習','5分類学習'])
            ax.set_title(label+'：'+title,fontsize=11);ax.set_ylabel('元の3分類のAccuracy（%）');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('図1　細かく学習してから3分類へ戻しても、統合の正解人数は増えなかった',fontsize=14)
    save(fig,'図1_3分類へ戻した主比較','通常の多クラスLR、C=0.1、元の3クラスの学習重みを維持。確率を合算してから6回答を集約。\n追加8名は既に探索済み。4・5分類自体のAccuracyを比較した図ではない。')

    fig,axes=plt.subplots(2,3,figsize=(10.5,10.0))
    for row,(scope,label) in enumerate(zip(scopes,['28名LOPO','旧20名→追加8名'])):
        for col,spec in enumerate(MAIN):
            ax=axes[row,col];r=pick(m,scope=scope,family='fusion',model='nominal',spec=spec,stage='fixed');cm=np.array(json.loads(r.cm))
            vmax=12 if row==0 else 5;ax.imshow(cm,cmap='Blues',vmin=0,vmax=vmax)
            for i in range(3):
                for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=15,color='white' if cm[i,j]>vmax/2 else 'black')
            ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS);ax.set_xlabel('予測')
            if col==0:ax.set_ylabel(label+'\n正解')
            ax.set_title(f'{len(SPECS[spec][1])}分類で学習→3分類\n{int(r.correct)}/{int(r.n)}名',fontsize=11)
    fig.suptitle('図2　統合モデルでは、固定条件の誤分類者も同じだった',fontsize=14)
    save(fig,'図2_元3分類の混同行列','行：筆記得点由来の正解P、列：確率合算後の予測。通常LR・C=0.1・元3クラス重み。\n追加群には高の正解例がない。',h_pad=6.5)

    labels={'k4':['<36','36–<44','44–<56','56以上'],
            'k5':['<28','28–<36','36–<44','44–<56','56以上']}
    fig,axes=plt.subplots(2,2,figsize=(10.6,9.6))
    for row,(scope,label) in enumerate(zip(scopes,['全28名','追加8名'])):
        for col,spec in enumerate(['k4','k5']):
            ax=axes[row,col];r=pick(m,scope=scope,family='fusion',model='nominal',spec=spec,stage='fixed');cm=np.array(json.loads(r.fine_cm));k=len(cm)
            ax.imshow(cm,cmap='Blues',vmin=0,vmax=12 if row==0 else 5)
            for i in range(k):
                for j in range(k):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=12,color='white' if cm[i,j]>(6 if row==0 else 2.5) else 'black')
            ax.set_xticks(range(k),labels[spec],rotation=25,ha='right',fontsize=9);ax.set_yticks(range(k),labels[spec],fontsize=9)
            ax.set_xlabel('予測した細分類の得点帯');ax.set_ylabel('正解の得点帯')
            ax.set_title(f'{label}：{k}分類そのものは{int(r.fine_correct)}/{int(r.n)}名',fontsize=11)
    fig.suptitle('図3　元の3分類への正解と、細かい得点帯への正解は別である',fontsize=14)
    save(fig,'図3_細分類そのものの混同行列','通常LR・統合・C=0.1。細分類の最大確率クラスを表示。元3分類では確率を合算して判定する。\n分類課題が異なるため、この正解率を3分類の正解率と直接比較して改善・悪化とはしない。',h_pad=3.)

    fig,axes=plt.subplots(1,2,figsize=(10.3,4.5))
    for ax,scope,title in zip(axes,scopes,['全28名LOPO','旧20名→追加8名']):
        matrix=np.zeros((3,4),int)
        for i,spec in enumerate(MAIN):
            for j,C in enumerate([.03,.1,.3,1.]):
                z=p[(p.scope==scope)&(p.spec==spec)&(p.model=='nominal')&(p.family=='fusion')&(p.stage=='C_grid')&np.isclose(p.C,C)]
                matrix[i,j]=z.truth.eq(z.predicted).sum()
        ax.imshow(matrix,cmap='Blues',vmin=0,vmax=28 if scope=='all28_LOPO' else 8,aspect='auto')
        for i in range(3):
            for j in range(4):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',fontsize=13,color='white' if matrix[i,j]>(14 if scope=='all28_LOPO' else 4) else 'black')
        ax.set_xticks(range(4),['0.03','0.1','0.3','1']);ax.set_yticks(range(3),['3分類学習','4分類学習','5分類学習']);ax.set_xlabel('正則化パラメータC');ax.set_title(title)
    fig.suptitle('図4　Cを変えても、細分類による統合の最高正解人数の更新はなかった',fontsize=13)
    save(fig,'図4_正則化Cの感度','セルは元の3分類での正解人数。通常LR・統合、学習重み・補正・集約は共通。\nこの表の最大値を見て、新しい最終条件を選んだわけではない。')

    dist=pd.read_csv(OUT/'label_distributions.csv');fig,ax=plt.subplots(figsize=(10,4.9))
    for j,(scope,label,color) in enumerate([('old20','旧20名の学習群','#4b8ea8'),('new8','追加8名の診断群','#d79761')]):
        row=pick(dist,scope=scope,spec='k5');counts=np.array(json.loads(row.counts));xx=np.arange(5)+(j-.5)*.34
        ax.bar(xx,100*counts/counts.sum(),width=.33,label=label,color=color)
        for x,n in zip(xx,counts):ax.text(x,100*n/counts.sum()+1,f'{n}/{counts.sum()}',ha='center',fontsize=10)
    ax.set_xticks(range(5),['低1\n<28点','低2\n28–<36点','中低\n36–<44点','中高\n44–<56点','高\n56点以上'])
    ax.set_ylim(0,75);ax.set_ylabel('群内の割合（%）');ax.legend(loc='upper right',fontsize=10);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('図5　細分化すると、学習群の少数クラスと群間の構成差が見える',fontsize=14)
    save(fig,'図5_5分類の学習群と追加群の構成','境界28・36・44・56点は探索用に固定した定義で、教育的な最適境界ではない。\n人数差・構成差の記述であり、追加群の録音や正解ラベルが不良という証明ではない。')

    within=pd.read_csv(OUT/'supplement/within_coarse_weight_metrics.csv');fig,axes=plt.subplots(1,2,figsize=(11.4,5.0),sharey=True)
    for ax,scope,title in zip(axes,scopes,['全28名LOPO','旧20名→追加8名']):
        for j,(kind,name,color) in enumerate([('original','元3クラス均等（主比較）','#2b718f'),
            ('fine','細分類を均等','#a1b2ba'),('within','元3均等＋内部均等（追加診断）','#d69b6a')]):
            for i,spec in enumerate(MAIN):
                if kind=='within':r=pick(within,scope=scope,family='fusion',spec=spec)
                else:r=pick(m,scope=scope,family='fusion',model='nominal',spec=spec,stage='fixed' if kind=='original' else 'weight_control')
                x=i+(j-1)*.24;ax.bar(x,100*r.accuracy,width=.23,color=color,label=name if i==0 else None)
                ax.text(x,100*r.accuracy+2,str(int(r.correct)),ha='center',fontsize=9)
        ax.set_xticks(range(3),['3分類学習','4分類学習','5分類学習']);ax.set_ylim(0,110);ax.set_title(title);ax.set_ylabel('元の3分類のAccuracy（%）');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[1].legend(loc='upper right',fontsize=8)
    fig.suptitle('図6　分類数だけでなく、何を均等に重く学習するかでも結果が変わる',fontsize=13)
    save(fig,'図6_学習重みの影響','棒の上は正解人数。通常LR・統合・C=0.1。\n内部均等は主結果を見た後の補助診断であり、事前の主比較や独立した改善の証拠ではない。')
    print('Six figures created: PNG/PDF/SVG',flush=True)


if __name__=='__main__':main()
