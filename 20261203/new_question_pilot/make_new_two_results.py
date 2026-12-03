"""Slide-ready comparison and predictions for the two-person pilot."""
from pathlib import Path

from make_progress_visuals import (HERE, FEATURES, PEOPLE, CORE, Data, aggregate, classify,
    np, pd, plt, line, rect, page, footer, BLUE, TEAL, INK, MUTED, LINE, LIGHT, RED, RED_BG, TEAL_BG, WHITE,
    SimpleImputer, RobustScaler, make_pipeline)
from scipy.stats import spearmanr

FEATURES = [*FEATURES, ('onset', '発声待ち時間', '秒')]


def compute():
    d=Data(); tr=np.arange(len(d.x)); y=d.coarse[d.who]
    a=pd.read_csv(HERE/'features/音声特徴_全14録音.csv').query('question_id != "normal"').sort_values(['pilot_id','question_id']).reset_index(drop=True)
    t=pd.read_csv(HERE/'three_input_transfer/12回答_テキスト特徴.csv')
    assert a[['pilot_id','question_id']].equals(t[['pilot_id','question_id']]) and len(a)==12 and len(d.ids)==28
    scores=pd.read_csv(HERE/'results/旧28名と新規2名の特徴比較.csv').set_index('feature')
    prior=pd.DataFrame(d.raw,columns=CORE).assign(person=d.who).groupby('person').mean().assign(rank=d.coarse)
    assert np.bincount(d.coarse).tolist()==[12,9,7]
    comparable={}
    for feature,_,_ in FEATURES:
        rr=scores.loc[feature]
        means=a.groupby('pilot_id')[feature].mean().reindex(PEOPLE).to_numpy()
        assert np.allclose(means,[rr.new_N01_mean,rr.new_N02_mean])
        assert np.isclose(rr.old28_rho,spearmanr(prior[feature],d.scores).statistic)
        comparable[feature]=(prior.groupby('rank')[feature].median().loc[[1,2]].to_list()+list(means),rr)
    t_old=d.g['text']; t_new=t[['sentence_score','vocabulary_score']].to_numpy(); au_old=d.raw; au_new=a[CORE].to_numpy()
    modes={'テキストのみ':(t_old,t_new),'音声のみ':(au_old,au_new),'統合型':(np.c_[t_old,au_old],np.c_[t_new,au_new])}
    hist=pd.read_csv(HERE/'three_input_transfer/被験者単位_三方式の予測.csv').set_index(['pilot_id','method'])
    results={}
    for mode,(old,new) in modes.items():
        pre=make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(old)
        p=classify(pre.transform(old),tr,y,pre.transform(new))
        for pid,ix in a.groupby('pilot_id').indices.items():
            q,_=aggregate(p[ix]); results[(mode,pid)]=q
            ref=hist.loc[(pid,mode)] if mode=='テキストのみ' else None
            if ref is not None: assert np.allclose([q[x] for x in ('p_low','p_middle','p_high')],ref[['p_low','p_middle','p_high']].to_numpy(float),atol=1e-10,rtol=0)
    assert [results[(mode,pid)]['prediction'] for mode in modes for pid in PEOPLE]==['高','高','低','高','低','高']
    return comparable, results


def trends(data):
    f=page('結果 1｜音声特徴','従来の音声3特徴：過去28名と新規2名の比較',
           '基準音声補正なし。過去は「中」「高」群、新規はAを「中」、Bを「高」と仮定。')
    limits={'run_mean':(1.10,np.arange(0,1.01,.25)),'ratio':(75,np.arange(0,61,20)),
            'onset':(4.6,np.arange(0,5,1))}
    bottom,height=.307,.305
    for j,(key, name, unit) in enumerate(FEATURES):
        x=.195+j*.257
        values,rr=data[key]
        line(f,x,.716,name,16,INK,'bold')
        line(f,x,.664,f'過去28名：得点との順位相関 {rr.old28_rho:+.3f}',9.6,MUTED)
        ax=f.add_axes([x,bottom,.238,height]); scale=100 if unit=='%' else 1
        maxx,ticks=limits[key]
        ax.set_xlim(0,maxx);ax.set_ylim(-.53,3.53)
        ax.set_xticks(ticks)
        ax.set_yticks([]); ax.tick_params(length=0,labelsize=9.2,labelcolor=MUTED,pad=5)
        ax.grid(axis='x',color=LINE,lw=.8);ax.set_axisbelow(True)
        ax.spines[['top','left','right','bottom']].set_visible(False)
        ax.axhline(1.5,color=LINE,lw=1)
        for k,(cat,v,color) in enumerate(zip(['過去：中（9名）','過去：高（7名）','新規：A（64点）','新規：B（72点）'], values, [BLUE,TEAL,BLUE,TEAL])):
            y=3-k
            ax.barh(y,v*scale,.46,color=color,alpha=.56 if k<2 else 1,zorder=3)
            fmt=f'{v*100:.1f}%' if unit=='%' else f'{v:.2f}秒' if key=='onset' else f'{v:.3f}秒'
            ax.annotate(fmt,(v*scale,y),(4,0),textcoords='offset points',va='center',ha='left',fontsize=9.9,color=INK,weight='bold')
            if j==0: line(f,.052,bottom+height*(y+.53)/4.06,cat,10.5,INK,'bold' if k>=2 else 'regular')
        count=int(rr.q_N01_greater if key=='onset' else rr.q_N02_greater)
        sign='＜' if key=='onset' else '＞'
        line(f,x,.251,f'新規2名：B {sign} A は6問中{count}問',10.5,MUTED)
    footer(f,'新規2名では連続発話・発話割合で B ＞ A、発声待ち時間では B ＜ A。',
           '過去群は各人の6回答平均の中央値。新規は各自の6回答平均。発声待ち時間は録音開始から最初の検出音まで。')
    return f


def predictions(result):
    f=page('結果 2｜理解度推定','新規2名の推定結果：従来の音声3特徴・補正なし',
           '過去28名で学習。音声3特徴：平均連続発話時間、内部発話割合、発声待ち時間。')
    specs=[(.05,.241),(.299,.321),(.629,.321)]
    for (x,w),title in zip(specs,['入力方式','被験者A（筆記64点・仮「中」）','被験者B（筆記72点・仮「高」）']):
        rect(f,x,.643,w,.081,BLUE,BLUE,.008)
        line(f,x+w/2,.683,title,12.3,WHITE,'bold',ha='center')
    for j,mode in enumerate(['テキストのみ','音声のみ','統合型']):
        yy=.562-j*.125
        x,w=specs[0]; rect(f,x,yy-.052,w,.104,LIGHT,LINE,.007)
        line(f,x+.016,yy+.009,mode,15.3,INK,'bold')
        line(f,x+.016,yy-.024,{'テキストのみ':'文章難易度・専門語彙難易度','音声のみ':'従来の音声3特徴','統合型':'テキスト2特徴＋音声3特徴'}[mode],9.8,MUTED)
        for (x,w),pid,expected in zip(specs[1:],PEOPLE,['中','高']):
            q=result[mode,pid]; label=q['prediction']; agree=label==expected; bg,c=(TEAL_BG,TEAL) if agree else (RED_BG,RED)
            rect(f,x,yy-.052,w,.104,bg,WHITE,.007)
            p0,p1,p2=[q[k] for k in ['p_low','p_middle','p_high']]
            line(f,x+w/2,yy+.018,f'{label}　{max(p0,p1,p2):.2%}',17,c,'bold',ha='center')
            line(f,x+w/2,yy-.023,f'低 {p0:.2%}  ／  中 {p1:.2%}  ／  高 {p2:.2%}',9.5,MUTED,ha='center')
    line(f,.051,.229,'緑＝仮ラベルと一致、赤＝不一致。表示は6回答を確信度で加重平均した予測確率。',10.8,MUTED)
    footer(f,'テキストのみは A「高」／B「高」、音声のみと統合型は A「低」／B「高」。',
           '新規2名の低・中・高は仮ラベル。どの方式が正しいかや、分類精度を検証した結果ではない。')
    return f


def main():
    data,results=compute()
    out=HERE/'progress_figures'
    old=out/'新規2名_過去被験者との音声特徴比較.png'
    added=out/'新規2名_3方式の推定結果_音声3特徴_補正なし.png'
    if added.exists(): raise FileExistsError(added)
    for dest,fig in [(old,trends(data)),(added,predictions(results))]:
        fig.savefig(dest,dpi=200,facecolor=WHITE);plt.close(fig);print(dest)


if __name__=='__main__': main()
