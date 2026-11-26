"""Visualize the actual holdout confusion matrices behind the exclusion ranges."""
import ast
from pathlib import Path

from matplotlib.patches import Rectangle
from make_holdout_confusion_comparison import CMAP, CLASSES
from make_weekly_progress_figures import (
    BLUE, INK, MUTED, TEAL, TEAL_BG, WHITE, PdfPages, line, np, one, pd, plt, rect,
)

HERE = Path(__file__).resolve().parent
SRC = HERE/'pre_split_exclusion'
OUT = HERE/'holdout_rescoring_figures'
MODELS = ('text', 'audio', 'fusion')
NAMES = ('テキストのみ', '音声のみ', 'テキスト＋音声')
PREFIX = '事前除外の混同行列'


def load():
    summary = pd.read_csv(SRC/'summary_by_combination.csv')
    ranges = pd.read_csv(SRC/'ranges_by_count.csv')
    with np.load(SRC/'split_predictions.npz', allow_pickle=False) as z:
        conditions = z['exclusion'].tolist()
        order = z['models'].tolist()
        tests = z['matched_baseline_tests'][z['selected_index']]
        truth = z['truth'][tests]
        pred = z['predictions']
        assert pred.shape == (32, 5000, 3, 6)
        for r in summary.itertuples():
            i, j = conditions.index(r.excluded), order.index(r.model)
            counted = np.bincount((3*truth[i]+pred[i,:,j,:]).ravel(), minlength=9).reshape(3,3)
            assert np.array_equal(counted,ast.literal_eval(r.cm))
            assert np.isclose(counted.trace()/counted.sum(),r.accuracy)
    cases={}
    for m in MODELS:
        for n in range(6):
            row=one(ranges,n_excluded=n,model=m)
            conditions=(row.lowest_accuracy,row.highest_accuracy) if row.combinations>1 else (row.lowest_accuracy,)
            records=[one(summary,n_excluded=n,model=m,excluded=c) for c in conditions]
            assert np.isclose(records[0].accuracy,row.min_accuracy) and np.isclose(records[-1].accuracy,row.max_accuracy)
            cases[m,n]=[(r.accuracy,np.asarray(ast.literal_eval(r.cm)),r.excluded) for r in records]
    return cases


def page(title, subtitle):
    f=plt.figure(figsize=(14.4,8.1),facecolor=WHITE)
    line(f,.049,.945,'被験者の事前除外の検証',12,TEAL,'bold')
    line(f,.049,.886,title,25,INK,'bold')
    line(f,.049,.829,subtitle,12,MUTED)
    return f


def matrix(fig, b, counts, dense=False):
    ax=fig.add_axes(b)
    ax.set(xlim=(0,3),ylim=(3,0))
    ax.axis('off')
    for i,lbl in enumerate(CLASSES):
        ax.text(i+.5,-.12,lbl,ha='center',va='bottom',fontsize=9 if dense else 11,color=INK,clip_on=False)
        ax.text(-.10,i+.5,lbl,ha='right',va='center',fontsize=9 if dense else 11,color=INK,clip_on=False)
    for y in range(3):
        n=int(counts[y].sum())
        assert n>0
        for x in range(3):
            pct=counts[y,x]/n
            bg=CMAP(pct)
            ax.add_patch(Rectangle((x+.018,y+.027),.964,.946,facecolor=bg,lw=0))
            if x==y:
                ax.add_patch(Rectangle((x+.048,y+.067),.904,.866,facecolor='none',edgecolor=TEAL,lw=.8))
            fg=WHITE if pct>=.60 else INK
            ax.text(x+.5,y+.35,f'{pct:.1%}',va='center',ha='center',fontsize=9.4 if dense else 13,
                    color=fg,weight='bold')
            ax.text(x+.5,y+.71,f'{counts[y,x]:,}',va='center',ha='center',
                    fontsize=7.6 if dense else 9,color=fg)


def overview(cases):
    f=page('事前除外なし・5名除外の混同行列',
           '行＝正解、列＝推定。各マスは正解クラス内の割合と延べ件数（各条件5,000分割×評価6名）。')
    bcols=(.234,.638); w=.306
    for x,n in zip(bcols,[0,5]):
        rect(f,x,.729,w,.066,TEAL_BG,TEAL_BG)
        line(f,x+w/2,.762,'除外なし（学習22名）' if n==0 else '5名除外（学習17名）',15,TEAL,'bold',ha='center')
    for i,(m,name) in enumerate(zip(MODELS,NAMES)):
        y=.577-.194*i
        line(f,.049,y+.061,name,15,INK,'bold')
        for x,n in zip(bcols,[0,5]):
            ac,cm,_=cases[m,n][0]
            line(f,x+w/2,y-.013,f'全体の正解率 {ac:.1%}',10,MUTED,'bold',ha='center')
            matrix(f,[x,y+.010,w,.112],cm)
    rect(f,.049,.058,.895,.085,TEAL_BG,TEAL_BG)
    line(f,.067,.107,'除外後は評価対象も変わるため、精度の差を学習への効果とはみなせない。',14,TEAL,'bold')
    line(f,.067,.078,'5名は学習・評価に分ける前に除外。件数は被験者の延べ評価で、独立した人数ではない。',9.5,MUTED)
    return f


def detail(cases,m,name):
    f=page(f'除外人数別の混同行列：{name}',
           '元の表の正解率の下限・上限に対応する組み合わせ。行＝正解、列＝推定。')
    for n in range(6):
        row,col=divmod(n,3)
        x=.049+.303*col; y=.481-.343*row
        rect(f,x,y,.287,.313,'#F2F6FA','#E0E9EE',r=.009)
        phrase=('除外なし' if n==0 else f'{n}名を除外')
        line(f,x+.017,y+.277,phrase,13,TEAL,'bold')
        for j,(accuracy,counts,_) in enumerate(cases[m,n]):
            single=len(cases[m,n])==1
            start=x+.071 if single else x+.032+.139*j
            width=.147 if single else .111
            label='正解率' if single else ['下限','上限'][j]
            line(f,start+width/2,y+.208,f'{label} {accuracy:.1%}',10,INK,'bold',ha='center')
            matrix(f,[start,y+.023,width,.141],counts,dense=True)
    line(f,.049,.089,'各マス：正解クラス内の割合／延べ件数（1組み合わせにつき評価6名×5,000分割）。',11,MUTED)
    line(f,.049,.048,'下限・上限はモデルごとに選んだ条件。除外対象が変わると、評価対象も変わる。',10,MUTED)
    return f


def main():
    data=load()
    suffixes=('0名と5名の比較','テキストのみ','音声のみ','テキストと音声')
    pdf=OUT/f'{PREFIX}_全条件比較.pdf'
    png=[OUT/f'{PREFIX}_{s}.png' for s in suffixes]
    if any(p.exists() for p in [pdf,*png]):
        raise FileExistsError('既存出力は上書きしません。')
    with PdfPages(pdf) as b:
        figs=[overview(data)]+[detail(data,m,n) for m,n in zip(MODELS,NAMES)]
        for f,p in zip(figs,png):
            f.savefig(p,dpi=225,facecolor=WHITE)
            b.savefig(f,facecolor=WHITE)
            plt.close(f)


if __name__=='__main__':
    main()
