"""Generate presentation figures and paired diagnostics from the completed searches."""
import json
from pathlib import Path
import argparse

from make_weekly_progress_figures import (
    BLUE, TEAL, TEAL_BG, RED, RED_BG, MUTED, INK, WHITE, line, rect, pd, np, plt,
)
from search_score_features_classifiers import DIR, METHODS, MODS, SEED
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
ADDITION=HERE/'scoring_feature_single_additions_verified'
PERSON=HERE/'scoring_feature_participant_units'
REPEAT=HERE/'scoring_feature_classifier_repeated_verified'
DIRECT=HERE/'scoring_repeated_feature_diagnostics'
PUB=DIR/'発表図表'
BASE='従来LR・従来特徴'
JOINT='特徴と分類器を同時選択'
PAGES=['テキストのみ','音声のみ','テキスト＋音声']
SHORT=dict(uniform='均一4点',inverse='逆数配点',blend='半々配点',linear='不正解率で加点',
           tier='難易度3段階',discr='不正解率＋識別力',irt='正則化2PL IRT')


def page(label,title,subtitle):
    f=plt.figure(figsize=(13.33,7.5),facecolor=WHITE)
    line(f,.05,.94,label,12,TEAL,'bold')
    line(f,.05,.866,title,24,INK,'bold')
    line(f,.05,.793,subtitle,13,MUTED)
    return f


def save(f,out,name):
    f.savefig(out/f'{name}.png',dpi=220,facecolor=WHITE)
    f.savefig(out/f'{name}.pdf',facecolor=WHITE)
    plt.close(f)


def classify_figure(out,t):
    f=page('28名の理解度推定','特徴・分類器を選び直すと、正解人数はどう変わるか',
           '28名LOPO。評価対象者は、配点・前処理・特徴・分類器の決定に使わない。')
    data=t[(t.scope=='LOPO')&t.stage.isin([BASE,JOINT])].set_index(['method','mode','stage'])
    columns=[(.05,.24),(.29,.22),(.51,.22),(.73,.22)]
    for j,((x,w),label) in enumerate(zip(columns,['採点方式',*PAGES])):
        bg=TEAL if j==3 else BLUE
        rect(f,x+.002,.682,w-.004,.067,bg,bg,r=.009)
        line(f,x+w/2,.715,label,13,WHITE,'bold',ha='center')
    for i,k in enumerate(METHODS):
        y=.645-i*.067
        x,w=columns[0]
        rect(f,x+.002,y-.029,w-.004,.058,'#eef3f8','#eef3f8',r=.004)
        line(f,x+.015,y,SHORT[k],12.5,INK,'bold',ha='left')
        for (x,w),m in zip(columns[1:],MODS):
            a=int(data.loc[(k,m,BASE),'correct']);b=int(data.loc[(k,m,JOINT),'correct'])
            bg=TEAL_BG if b>a else RED_BG if b<a else '#eff4f8'
            fg=TEAL if b>a else RED if b<a else INK
            rect(f,x+.002,y-.029,w-.004,.058,bg,bg,r=.004)
            line(f,x+w/2,y,f'{a} → {b} 名',15,fg,'bold',ha='center')
    line(f,.05,.151,'各セル：従来の特徴＋ロジスティック回帰 → 特徴と分類器を学習側だけで選定（28名中の正解人数）。',11,MUTED)
    line(f,.05,.09,'採点を変えると正解ラベルも変わるため、色は同じ採点方式の中での増減を示す。',11,MUTED)
    save(f,out,'図1_LOPOでの基準と探索方式の比較')


def scatter(out):
    f=page('相関と分類性能の比較','得点と強く相関する特徴でも、追加すれば良くなるとは限らない',
           '従来の統合特徴に1特徴だけ追加。点は候補1つ。横軸は学習側の順位相関の絶対値の平均。')
    data=pd.read_csv(ADDITION/'各特徴を1つ加えたときの結果.csv')
    name1='長いポーズ後2秒の活動割合（補正前）'
    name2='活動区間のスペクトル変化量（補正前）'
    for l,m,title in [(.12,'uniform','均一4点'),(.58,'linear','不正解率で加点')]:
        g=data[(data.scope=='LOPO')&(data.method==m)&(data['mode']=='fusion')]
        base=int(g[g.feature.eq('追加なし')].correct.iloc[0])
        full=g[g.feature.ne('追加なし')]
        ax=f.add_axes([l,.275,.345,.40])
        ax.axhline(0,color=MUTED,ls='--',lw=1)
        ax.scatter(full.mean_abs_rho_train,full.correct-base,c=BLUE,s=24,alpha=.32)
        for name,sub,color,offset in [(name1,'長いポーズ後の活動',TEAL,(-91,-21)),(name2,'スペクトル変化量',RED,(7,2))]:
            z=full[full.feature.eq(name)].iloc[0]
            ax.scatter([z.mean_abs_rho_train],[z.correct-base],c=color,s=42,zorder=6)
            ax.annotate(sub,(z.mean_abs_rho_train,z.correct-base),xytext=offset,textcoords='offset points',
                        fontsize=9.4,color=color)
        ax.set(xlim=(0,.85),ylim=(-6,5.5),xticks=[0,.2,.4,.6,.8],yticks=[-5,0,5])
        if m=='uniform':
            ax.set_ylabel('正解人数の増減',color=MUTED,fontsize=11,labelpad=9)
        ax.tick_params(length=0,labelcolor=MUTED)
        ax.spines[['top','right']].set_visible(False)
        line(f,l,.709,title,15,INK,'bold')
        line(f,l+.173,.208,'得点との相関の強さ（|ρ|）',11,MUTED,ha='center')
    line(f,.05,.096,'固定の追加候補を同じ28名で比較した探索結果。特定の特徴が理解度の原因であることは示さない。',10.8,MUTED)
    save(f,out,'図2_得点との相関と特徴追加効果')


def resampling(out,tab):
    assert tab.n_splits.nunique()==1
    num=int(tab.n_splits.iloc[0])
    f=page('22名学習・6名評価の反復','学習する人を変えても、探索方式は有利か',
           f'あらかじめ抽選した{num:,}分割におけるテキスト＋音声の平均。比較する評価6名は各回共通。')
    g=tab[tab['mode'].eq('fusion')].set_index(['method','stage'])
    dsp=[('特徴のみ','特徴だけ選択'),('分類器のみ','分類器だけ選択'),('同時選択','両方選択')]
    axes=f.add_axes([.269,.19,.602,.49])
    rows=np.arange(len(METHODS))
    colors=[BLUE,RED,TEAL]
    for (series,title),color,off in zip(dsp,colors,[-.2,0,.2]):
        aa=np.array([100*g.loc[(m,series),'average_paired_delta'] for m in METHODS])
        axes.barh(rows+off,aa,height=.17,color=color,label=title)
        for r,y in zip(aa,rows+off):
            axes.text(r+(.13 if r>=0 else -.13),y,f'{r:+.1f}',ha='left' if r>=0 else 'right',
                      va='center',color=INK,fontsize=8.5)
    axes.set(ylim=(6.55,-.55),yticks=rows,yticklabels=list(SHORT.values()),xlabel='従来方式との差（パーセントポイント）')
    axes.set_xlim(min(-2,axes.get_xlim()[0]-1),max(3,axes.get_xlim()[1]+1))
    axes.axvline(0,color=MUTED,lw=1)
    axes.grid(axis='x',color='#dbe5eb',lw=.7);axes.set_axisbelow(True)
    axes.tick_params(length=0,labelsize=10,labelcolor=MUTED)
    axes.spines[['top','left','right']].set_visible(False)
    axes.legend(loc='lower right',bbox_to_anchor=(1.08,1.015),ncol=3,frameon=False,fontsize=10)
    line(f,.05,.057,f'{num:,}分割は同じ28名の組み替え。未知の被験者への外部検証ではない。',10.5,MUTED)
    save(f,out,'図3_分割を変えた場合の正解率の差')


def paired(out,pred):
    rows=[]
    rng=np.random.default_rng(SEED+181)
    draw=rng.integers(0,28,(5000,28))
    a=pred[pred.scope.eq('LOPO')]
    for (m,v),z in a.groupby(['method','mode'],sort=False):
        ref=z[z.stage.eq(BASE)].set_index('person').sort_index()
        for lab,g in z.groupby('stage',sort=False):
            g=g.set_index('person').loc[ref.index]
            assert g.truth.equals(ref.truth)
            x=g.pred.eq(g.truth).astype(int).to_numpy()-ref.pred.eq(ref.truth).astype(int).to_numpy()
            boot=x[draw].mean(1)
            rows.append(dict(method=m,mode=v,stage=lab,paired_change=x.mean(),
                             conditional_bootstrap_q025=np.quantile(boot,.025),conditional_bootstrap_q975=np.quantile(boot,.975),
                             n_improved=int(sum(x==1)),n_worsened=int(sum(x==-1)),note='fixed OOF predictions; does not refit'))
    pd.DataFrame(rows).to_csv(out/'被験者対応差と参考区間.csv',index=False,encoding='utf-8-sig')


def frequency(out):
    a=pd.read_csv(DIR/'選定と特徴相関.csv')
    s=a[(a.scope=='LOPO')&(a.stage=='特徴の選択')][['outer_test','method','mode','recipe','feature','rho']]
    z=a[(a.scope=='LOPO')&(a.stage==JOINT)][['outer_test','method','mode','recipe','classifier']]
    v=z.merge(s,on=['outer_test','method','mode','recipe'],validate='one_to_many')
    f=v.groupby(['method','mode','feature']).agg(picks=('feature','size'),mean_signed_spearman=('rho','mean')).reset_index()
    f.sort_values(['method','mode','picks'],ascending=[True,True,False]).to_csv(
        out/'同時選択で採用された特徴.csv',index=False,encoding='utf-8-sig')


def main():
    p=argparse.ArgumentParser();p.add_argument('--no-repeat',action='store_true')
    p.add_argument('--repeat-only',action='store_true')
    p.add_argument('--refresh-generated-figures',action='store_true')
    a=p.parse_args()
    if a.repeat_only:
        resampling(PUB,pd.read_csv(REPEAT/'反復のまとめ.csv'))
        return
    primary=pd.read_csv(DIR/'LOPO_選定結果.csv')
    pred=pd.read_csv(DIR/'被験者別_選定あり.csv')
    tab=None if a.no_repeat else pd.read_csv(REPEAT/'反復のまとめ.csv')
    if a.refresh_generated_figures:
        classify_figure(PUB,primary);scatter(PUB)
        return
    PUB.mkdir(parents=False,exist_ok=False)
    classify_figure(PUB,primary);scatter(PUB)
    if tab is not None:resampling(PUB,tab)
    paired(PUB,pred);frequency(PUB)


if __name__=='__main__':main()
