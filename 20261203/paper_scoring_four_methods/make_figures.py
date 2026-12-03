"""Four archived train-27-only scoring comparisons, with audited tables and figures."""
import argparse
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SRC=ROOT/'diagnosis/paper_scoring_alternatives_lopo'
OUT=HERE/'figures_and_tables'
sys.path.insert(0,str(ROOT/'diagnosis'))
from make_weekly_progress_figures import plt, pd, np, INK, MUTED, BLUE, TEAL, RED, LINE, LIGHT, TEAL_BG, WHITE, line, rect, save
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

METHODS=['uniform','inverse','linear','tier']
NAMES=dict(zip(METHODS,['均一4点','逆数配点','不正解率で加点','正答率の3段階']))
MODELS={'text':'テキストのみ','audio3':'音声のみ','fusion3':'テキスト＋音声'}
LEVEL=np.array(['低','中','高'])
COLS=['#dce9f3','#f5eacc','#d8ede7']


def read(name):
    a=pd.read_csv(SRC/name)
    return a[a.scope.eq('train27_only')&a.method.isin(METHODS)].copy()


def savecsv(data,name):
    pd.DataFrame(data).to_csv(OUT/name,index=False,encoding='utf-8-sig')


def inputs():
    data=read('全28名の方式別得点.csv');r=read('LOPO被験者別予測.csv');archive=read('LOPO評価結果.csv')
    assert len(data)==112 and len(r)==336 and len(archive)==12
    s=data.pivot(index='participant_id',columns='method',values='score')[METHODS]
    y=data.pivot(index='participant_id',columns='method',values='label_code')[METHODS].loc[s.index]
    assert np.array_equal(np.searchsorted([36,56],s.round(10),side='right'),y)
    p={m:r[r.model.eq(m)].pivot(index='participant_id',columns='method',values='pred')[METHODS].loc[s.index] for m in MODELS}
    ref=archive.set_index(['method','model']);accuracy=[];matrices={};matrix_csv=[];truth=[]
    for k in METHODS:
        q=np.bincount(3*y.uniform+y[k],minlength=9).reshape(3,3)
        assert (q[np.triu_indices(3,1)]==0).all() and q[2,0]==0
        truth.append(dict(方式=NAMES[k],低=int(q[:,0].sum()),中=int(q[:,1].sum()),高=int(q[:,2].sum()),
                         均一と異なる人数=int(28-q.trace()),中から低=int(q[1,0]),高から中=int(q[2,1]),低から高または高から低=int(q[2,0]+q[0,2])))
        for m in MODELS:
            mat=np.bincount(3*y[k]+p[m][k],minlength=9).reshape(3,3);matrices[k,m]=mat
            z=ref.loc[(k,m)];assert np.array_equal(mat,json.loads(z.confusion_matrix)) and z.correct==mat.trace()
            accuracy.append(dict(方式=NAMES[k],入力=MODELS[m],正解人数=int(mat.trace()),評価人数=28,正解率=float(z.accuracy),
                Macro_F1=float(z.macro_f1),中理解度正解=int(mat[1,1]),中理解度人数=int(mat[1].sum()),中理解度再現率=float(z.mid_recall)))
            for j in range(3):matrix_csv.append(dict(方式=NAMES[k],入力=MODELS[m],正解=LEVEL[j],**{f'予測{LEVEL[h]}':int(mat[j,h]) for h in range(3)}))
    detail=pd.DataFrame(index=s.index)
    for k in METHODS:
        detail[NAMES[k]+'得点']=s[k];detail[NAMES[k]+'正解']=LEVEL[y[k]]
        for mode in MODELS:detail[NAMES[k]+MODELS[mode]+'予測']=LEVEL[p[mode][k]]
    detail['得点の幅']=s.max(1)-s.min(1);detail['採点で正解が変わる']=y.nunique(1)>1
    detail['すべての方式での正解ラベル数']=y.nunique(1)
    detail['範囲_正解']=y.max(1)-y.min(1)
    pred_stat=[]
    for m in MODELS:
        same=p[m].nunique(1)>1;span=p[m].max(1)-p[m].min(1)
        detail[MODELS[m]+'の予測が変わる']=same
        detail[MODELS[m]+'の予測幅']=span
        pred_stat.append(dict(入力=MODELS[m],予測が変わった人数=int(same.sum()),低と高の両方が出た人数=int(span.eq(2).sum()),
            低と高の両方が出た被験者='/'.join(span.index[span.eq(2)])))
    stats=dict(正解が変わった人数=int((y.nunique(1)>1).sum()),正解が低と高をまたいだ人数=int(((y.max(1)-y.min(1))==2).sum()),
        得点幅中央値=float(detail.得点の幅.median()),得点幅最大=float(detail.得点の幅.max()),得点幅が10点以上=int(detail.得点の幅.ge(10).sum()))
    return s,y,p,truth,accuracy,matrices,matrix_csv,detail,pred_stat,stats


def setup(title,desc,size=(13.33,7.5)):
    fig=plt.figure(figsize=size,facecolor=WHITE)
    line(fig,.038,.953,'筆記テストの再採点  /  旧28名・被験者単位LOPO',11,TEAL,'bold')
    line(fig,.038,.895,title,24,INK,'bold')
    line(fig,.038,.832,desc,11.2,MUTED)
    return fig


def heat(ax,m,com=None,small=False):
    c=m.astype(float);op=c/c.sum(1,keepdims=True)
    ax.imshow(op,cmap=LinearSegmentedColormap.from_list('bl',['#eff4f8',BLUE if com is None else com]),vmin=0,vmax=1)
    for j,k in np.ndindex((3,3)):
        ax.text(k,j,str(m[j,k]),ha='center',va='center',fontsize=15 if small else 17,
                color=WHITE if op[j,k]>.64 else INK,weight='bold' if j==k else 'normal')
    ax.set(xticks=range(3),yticks=range(3),xticklabels=LEVEL,yticklabels=LEVEL);ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelsize=8.8 if small else 10,labelcolor=MUTED,pad=3)


def overview(truth,accuracy):
    f=setup('採点で変わった正解ラベルと、分類精度','低・中・高の境界は全方式共通（36点・56点）。全体は28名、「中」の再現率は正解が「中」の人数が分母。')
    names=['採点方式','正解：低 / 中 / 高','均一からの変更','テキストのみ','音声のみ','テキスト＋音声','統合で「中」を正解']
    xs=np.array([.038,.199,.359,.516,.613,.708,.829,.962])
    for i,label in enumerate(names):
        left,right=xs[i:i+2];rect(f,left+.002,.699,right-left-.004,.070,TEAL if i<3 else BLUE,TEAL if i<3 else BLUE,.006)
        line(f,(left+right)/2,.736,label,10.5,WHITE,'bold',ha='center')
    for r,(k,z) in enumerate(zip(METHODS,truth)):
        ypos=.627-r*.109;a=[q for q in accuracy if q['方式']==NAMES[k]];j=a[-1]
        moved=f'{z["均一と異なる人数"]}名' if k=='uniform' else f'{z["均一と異なる人数"]}名\n中→低 {z["中から低"]} / 高→中 {z["高から中"]}'
        vals=[NAMES[k],f'{z["低"]} / {z["中"]} / {z["高"]} 名',moved]+[f'{j0["正解人数"]}/28\n{j0["正解率"]:.1%}' for j0 in a]+[f'{j["中理解度正解"]}/{j["中理解度人数"]}\n{j["中理解度再現率"]:.1%}']
        for i,val in enumerate(vals):
            left,right=xs[i:i+2];hi=(i==3 and k=='linear') or (i>=4 and k=='uniform')
            color=TEAL_BG if hi else LIGHT;rect(f,left+.002,ypos-.045,right-left-.004,.090,color,LINE,.006)
            line(f,(left+right)/2,ypos,val,10 if i==2 else 12.3,TEAL if hi else INK,'bold' if hi or i==0 else 'regular',ha='center')
    line(f,.038,.163,'統合の全体正解率と中理解度の再現率は、4方式の中で均一4点が最も高かった。',12,TEAL,'bold')
    line(f,.038,.087,'正解ラベルの人数・構成は採点方式によって異なる。分類精度による比較は、採点法自体の妥当性を示すものではない。',9.5,MUTED)
    return f


def matrices_figure(matrices):
    f=setup('4つの採点方式 × 3つの入力：混同行列','行＝筆記テストによる正解　｜　列＝モデルの予測　｜　数字＝人数、色の濃さ＝行に占める割合',size=(14,12))
    for j,k in enumerate(METHODS):
        line(f,.235+.184*j,.785,NAMES[k],13,TEAL if j==0 else BLUE,'bold',ha='center')
    for i,(m,label) in enumerate(MODELS.items()):
        y=.576-i*.226
        line(f,.04,y+.079,label.replace('＋','\n＋') if m=='fusion3' else label,12,INK,'bold')
        for j,k in enumerate(METHODS):
            x=.166+.184*j;v=matrices[k,m]
            heat(f.add_axes([x,y,.137,.169]),v,TEAL if j==0 else BLUE,True)
            line(f,x+.0685,y-.040,f'全体 {v.trace()}/28  ｜  中 {v[1,1]}/{v[1].sum()}',9.4,MUTED,ha='center')
    line(f,.04,.051,'太字の対角線が正しく分類した人数。行の合計は、採点方式によって変わる。',10,MUTED)
    return f


def participant_figure(s,y,info):
    fig=setup('同じ被験者でも、採点方式で得点・正解ラベルが動く','各セルの数字は得点、色は低・中・高。右の横線は4方式中の最低点〜最高点。',size=(14,13))
    pts=s.max(1)-s.min(1);flips=y.nunique(1)>1
    order=pd.DataFrame({'changed':flips,'spread':pts}).sort_values(['changed','spread'],ascending=False,kind='stable').index
    left=fig.add_axes([.05,.085,.485,.688]);right=fig.add_axes([.57,.085,.359,.688],sharey=left)
    for i,c in enumerate(LEVEL):
        x=.048+.089*i;rect(fig,x,.787,.027,.023,COLS[i],COLS[i],.004);line(fig,x+.036,.798,c,9.5,INK)
    line(fig,.57,.800,f'正解の変更：{info["正解が変わった人数"]}/28名　｜　得点幅の中央値：{info["得点幅中央値"]:.1f}点',11,TEAL,'bold')
    for i,pid in enumerate(order):
        for j,k in enumerate(METHODS):
            lev=y.at[pid,k];left.add_patch(Rectangle((j-.48,i-.41),.96,.82,facecolor=COLS[lev],edgecolor='none'))
            left.text(j,i,f'{LEVEL[lev]} {s.at[pid,k]:.1f}',ha='center',va='center',fontsize=8.5,color=INK)
        v=s.loc[pid];p=pts[pid];c=TEAL if flips[pid] else MUTED
        right.hlines(i,v.min(),v.max(),color=c,lw=1.9,alpha=.8);right.plot(v.uniform,i,'o',color=c,ms=3.6)
        right.text(94,i,f'{p:.1f}点',va='center',fontsize=8.4,color=c)
    left.set(xlim=(-.5,3.5),ylim=(len(order)-.5,-.5),xticks=range(4),xticklabels=[NAMES[k] for k in METHODS],yticks=range(28),yticklabels=order)
    left.xaxis.tick_top();left.tick_params(length=0,labelsize=9,labelcolor=INK,pad=3);left.spines[:].set_visible(False)
    right.axvline(36,color=MUTED,ls='--',lw=.8,alpha=.7);right.axvline(56,color=MUTED,ls='--',lw=.8,alpha=.7)
    right.set(xlim=(0,105),xticks=[0,20,36,56,80],xlabel='得点（●＝均一4点）')
    right.text(94,-.84,'得点幅',va='bottom',fontsize=9.1,color=MUTED)
    right.tick_params(left=False,labelleft=False,length=0,labelsize=9,labelcolor=MUTED);right.spines[:].set_visible(False)
    for ax in (left,right):ax.axhline(int(flips.sum())-.5,color=TEAL,ls='--',lw=.95,alpha=.55)
    line(fig,.039,.050,'破線より上は正解ラベルが変わった10名。得点幅が大きくても、境界をまたがなければ分類は変わらない。',9.5,MUTED)
    return fig


def prediction_figure(y,p,stats):
    z=p['fusion3'];extreme=(z.max(1)-z.min(1)).eq(2);changes=z.ne(z.uniform,axis=0).sum(1)
    order=pd.DataFrame({'x':extreme,'n':changes,'truth':y.nunique(1)}).sort_values(['x','n','truth'],ascending=False,kind='stable').index
    f=setup('採点で正解が動いた人と、モデルの予測が動いた人','左＝筆記テストで決めた正解　｜　右＝テキスト＋音声モデルの予測。緑の枠＝予測に「低」「高」の両方が出た3名。',size=(13,12))
    for i,c in enumerate(LEVEL):
        x=.051+.091*i;rect(f,x,.776,.021,.023,COLS[i],COLS[i],.004);line(f,x+.031,.787,c,9.5,INK)
    line(f,.390,.787,'正解が低と高をまたいだ人：0名　／　予測が低と高をまたいだ人：3名',11.1,TEAL,'bold')
    for j,(a,cap) in enumerate([(y,'正解ラベル'),(z,'モデルの予測')]):
        x=.05+.490*j;ax=f.add_axes([x,.096,.413,.619]);line(f,x+.200,.749,cap,12,INK,'bold',ha='center')
        for r,pid in enumerate(order):
            for c,k in enumerate(METHODS):
                v=a.at[pid,k];ax.add_patch(Rectangle((c-.48,r-.41),.96,.82,facecolor=COLS[v],edgecolor='none'))
                ax.text(c,r,LEVEL[v],ha='center',va='center',fontsize=8.9,color=INK)
            if j==1 and extreme[pid]:ax.add_patch(Rectangle((-.49,r-.44),3.98,.88,facecolor='none',edgecolor=TEAL,lw=1.15))
        ax.set(xlim=(-.5,3.5),ylim=(27.5,-.5),xticks=range(4),xticklabels=[NAMES[k] for k in METHODS],yticks=range(28),yticklabels=order if j==0 else ['']*28)
        ax.xaxis.tick_top();ax.tick_params(length=0,labelcolor=INK,labelsize=8.8,pad=4);ax.spines[:].set_visible(False)
    line(f,.043,.052,'入力音声やモデルの構造は固定。採点変更で学習ラベルが変わり、正解の変化より予測の変化が大きい例がある。',9.4,MUTED)
    return f


def main(refresh=False):
    if OUT.exists() and not refresh:raise FileExistsError(OUT)
    s,y,p,t,a,m,mat,d,ps,stats=inputs();OUT.mkdir(exist_ok=refresh)
    savecsv(t,'採点方式別のクラス人数と変化.csv');savecsv(a,'4採点方式_分類精度.csv');savecsv(mat,'12混同行列_人数.csv')
    savecsv(d.rename_axis('被験者').reset_index(),'被験者別_得点と正解と予測の推移.csv');savecsv(ps,'予測の揺れ_入力別.csv')
    with PdfPages(OUT/'採点4方式_発表用図表.pdf') as bundle:
        for stem,figure in [('図1_採点別のラベル人数と精度',overview(t,a)),('図2_4採点方式の混同行列',matrices_figure(m)),
            ('図3_被験者28名の得点と正解ラベル',participant_figure(s,y,stats)),('図4_被験者別の正解と統合予測',prediction_figure(y,p,stats))]:
            save(figure,OUT,stem,bundle)
    (OUT/'検証.json').write_text(json.dumps(dict(**stats,scope='train27_only',participants=28,matrices_matched_archive=12,
        nominal_class_thresholds=[36,56],same_inputs_and_classifier=True),ensure_ascii=False,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--refresh-generated',action='store_true');main(ap.parse_args().refresh_generated)
