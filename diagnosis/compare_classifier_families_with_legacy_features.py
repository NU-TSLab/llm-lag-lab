"""Isolate classifier families while fixing the historical input features."""
import json

from search_score_features_classifiers import DIR, OPTIONS, values, np, pd, write
from summarize_scoring_feature_search import PUB, page, save
from make_weekly_progress_figures import BLUE, INK, MUTED, TEAL, RED, line

OUT=DIR/'従来特徴固定_分類器8系統.csv'


def table():
    a=pd.read_csv(DIR/'内側評価全結果.csv')
    a=a[a.recipe.eq('legacy')].sort_values(['inner_macro_f1','inner_UAR','inner_correct','k'],ascending=[False,False,False,True],kind='stable')
    key=['scope','outer_test','method','mode','classifier']
    pick=a.drop_duplicates(key)[key+['k','param']].copy()
    pick['person']=pick.outer_test.str.split(';');pick=pick.explode('person')
    b=pd.read_csv(DIR/'被験者別_固定全条件.csv').query('recipe=="legacy"')
    j=['scope','person','method','mode','classifier','k']
    pred=pick.merge(b[j+['truth','pred']],on=j,how='left',validate='one_to_one')
    assert not pred.pred.isna().any()
    base=b[b.k.eq(0)].set_index(['scope','person','method','mode'])
    pred['previous']=base.loc[pd.MultiIndex.from_frame(pred[['scope','person','method','mode']]),'pred'].to_numpy()
    rows=[]
    for key,g in pred.groupby(['scope','method','mode','classifier']):
        y=g.truth.to_numpy(int);z=g.pred.to_numpy(int); prev=g.previous.eq(g.truth).to_numpy()
        macro,bal,n,cm,r=values(y,z)
        rows.append(dict(**dict(zip(['scope','method','mode','classifier'],key)),correct=n,accuracy=n/len(y),n=len(y),
                         macro_f1=macro,uar=bal,middle_correct=int(cm[1,1]),middle_total=int(cm[1].sum()),
                         improved=int(((y==z)&~prev).sum()),worsened=int(((y!=z)&prev).sum()),
                         cm=json.dumps(cm.tolist()),parameters_selected=json.dumps(g.param.value_counts().to_dict())))
    return pd.DataFrame(rows)


def figure(t):
    a=t[(t.scope=='LOPO')&(t.method=='uniform')].set_index(['mode','classifier'])
    fam=list(dict.fromkeys(k for k,_ in OPTIONS));x=np.arange(len(fam))
    jp=['ロジスティック\n回帰','線形SVM','RBF-SVM','縮小LDA','k近傍法','Extra Trees','順序ロジスティック\n回帰','得点のRidge\n回帰']
    f=page('分類器による違い','同じ特徴量のまま、分類器だけを変更',
           '均一4点・28名LOPO。分類器ごとの設定値は学習側の内側LOPOで選択。')
    ax=f.add_axes([.095,.233,.85,.444])
    for i,(m,label,color) in enumerate([('text','テキストのみ',BLUE),('audio','音声のみ',RED),('fusion','テキスト＋音声',TEAL)]):
        h=np.array([a.loc[(m,n),'correct'] for n in fam],int)
        xx=x+(i-1)*.235;ax.bar(xx,h,color=color,width=.214,label=label)
        for k,n in zip(xx,h):ax.text(k,n+.5,str(n),ha='center',va='bottom',fontsize=8.4,color=INK)
    ax.set(xticks=x,xticklabels=jp,ylim=(0,29),yticks=[0,7,14,21,28],ylabel='正解人数（28名中）')
    ax.grid(axis='y',color='#dbe5eb',lw=.7);ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False);ax.tick_params(length=0,labelsize=9,labelcolor=MUTED)
    ax.legend(loc='lower right',bbox_to_anchor=(1.,1.015),ncol=3,frameon=False,fontsize=10,labelcolor=MUTED)
    line(f,.05,.092,'テキストのみではk近傍法が最多。音声のみ・テキスト＋音声ではロジスティック回帰が最多。',11,TEAL,'bold')
    save(f,PUB,'図6_従来特徴を固定した分類器別比較')


if __name__=='__main__':
    if OUT.exists():raise FileExistsError(OUT)
    t=table();write(DIR,OUT.name,t);figure(t)
