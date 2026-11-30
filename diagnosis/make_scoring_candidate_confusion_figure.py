"""Compare pre/post three-class errors under each fixed grading definition."""
import json

from summarize_scoring_feature_search import ADDITION, PUB, DIR, page, save, BASE
from make_weekly_progress_figures import INK, MUTED, TEAL, BLUE, WHITE, line, np, pd
from matplotlib.colors import LinearSegmentedColormap


def main():
    src=pd.read_csv(DIR/'LOPO_選定結果.csv').query('scope=="LOPO" and method=="uniform" and mode=="text"').set_index('stage')
    sel=pd.read_csv(ADDITION/'各特徴を1つ加えたときの結果.csv').query('scope=="LOPO" and method=="linear" and mode=="fusion"').set_index('feature')
    panels=[(src.loc[BASE],'従来：ロジスティック回帰'),(src.loc['分類器だけ選ぶ（従来特徴）'],'変更：k近傍法'),
            (sel.loc['追加なし'],'従来：3音声特徴'),(sel.loc['活動区間のスペクトル変化量（補正前）'],'変更：スペクトル変化量を追加')]
    f=page('28名LOPOの混同行列','改善した判定と、悪化した判定',
           '行＝筆記得点による正解、列＝モデルの予測。左右では採点法が異なる。')
    line(f,.277,.708,'均一4点｜テキストのみ',16,BLUE,'bold',ha='center')
    line(f,.75,.708,'不正解率で加点｜テキスト＋音声',16,TEAL,'bold',ha='center')
    for j,((row,title),x) in enumerate(zip(panels,[.076,.291,.55,.766])):
        tint=BLUE if j<2 else TEAL
        ax=f.add_axes([x,.247,.176,.347]);cm=np.asarray(json.loads(row.cm));s=cm.sum(1,keepdims=True)
        norm=np.divide(cm,s,out=np.zeros_like(cm,dtype=float),where=s>0)
        colors=LinearSegmentedColormap.from_list('matched',['#eff4f8',tint]);ax.imshow(norm,cmap=colors,vmin=0,vmax=1)
        for q in range(3):
            for w in range(3):
                ax.text(w,q,str(cm[q,w]),ha='center',va='center',fontsize=16,color=WHITE if norm[q,w]>.62 else INK,weight='bold' if q==w else 'normal')
        ax.set(xticks=[0,1,2],yticks=[0,1,2],xticklabels=['低','中','高'],yticklabels=['低','中','高'])
        ax.tick_params(length=0,labelcolor=MUTED,pad=4);ax.spines[:].set_visible(False)
        line(f,x+.088,.622,title,10.2,INK,'bold',ha='center')
        line(f,x+.088,.190,f'正解 {int(row.correct)}/28 名',13,tint,'bold',ha='center')
    line(f,.05,.087,'各マスは人数。色の濃さは、同じ正解クラスの人がその予測へ入った割合。',10.5,MUTED)
    save(f,PUB,'図7_改善候補と従来法の混同行列')


if __name__=='__main__':main()
