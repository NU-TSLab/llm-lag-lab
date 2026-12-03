"""Render the anonymized 28-participant LOPO probability table as one PNG."""
from pathlib import Path

from make_weekly_progress_figures import (
    plt, np, pd, line, rect, INK, MUTED, BLUE, TEAL, RED,
    LINE, LIGHT, TEAL_BG, RED_BG, WHITE,
)

HERE=Path(__file__).resolve().parent
MODES=['text','audio','fusion']
MODE_LABELS=['テキストのみ','音声のみ','統合型']
CLASSES='低中高'
PROBABILITY_COLUMNS=['p_low','p_mid','p_high']


def main():
    dest=HERE/'figures/表_従来28名LOPO_3方式の予測確率.png'
    if dest.exists():
        raise FileExistsError(dest)
    frame=pd.read_csv(HERE/'tables/participant_predictions.csv')
    d=frame[(frame.scope=='lopo')&frame.model.isin(MODES)].set_index(['participant_id','model'])
    ids=sorted(set(d.index.get_level_values('participant_id')))
    assert len(ids)==28 and len(d)==84 and d.index.is_unique
    assert d.groupby(level=0).true.nunique().eq(1).all()
    prob=d[PROBABILITY_COLUMNS].to_numpy()
    assert np.allclose(prob.sum(1),1.) and np.array_equal(prob.argmax(1),d.pred.to_numpy())
    n_ok=d.assign(correct=d.pred.eq(d.true)).groupby(level='model').correct.sum().reindex(MODES)
    assert n_ok.to_list()==[14,22,23]

    f=plt.figure(figsize=(16,9),facecolor=WHITE)
    line(f,.037,.951,'従来データの評価   |   被験者単位LOPO',13,TEAL,'bold')
    line(f,.037,.899,'従来28名の予測確率：テキスト・音声・統合型',26,INK,'bold')
    line(f,.037,.851,'各方式は「低・中・高」の順（%）。太字が最終判定。緑は正解、赤は誤分類。',13,MUTED)
    col_widths=np.array([.042,.061,.118,.118,.118]); table_width=float(col_widths.sum())
    for left,part in zip([.037,.507],[ids[:14],ids[14:]]):
        bx=left+np.r_[0.,col_widths.cumsum()]
        rect(f,left,.744,table_width,.075,BLUE,BLUE,.007)
        line(f,(bx[0]+bx[1])/2,.782,'ID',10.5,WHITE,'bold',ha='center')
        line(f,(bx[1]+bx[2])/2,.782,'得点・正解',10.5,WHITE,'bold',ha='center')
        for m,mode in enumerate(MODE_LABELS):
            l,r=bx[m+2:m+4]
            line(f,(l+r)/2,.795,mode,11.1,WHITE,'bold',ha='center')
            for k,label in enumerate(CLASSES):
                line(f,l+(k+.5)*(r-l)/3,.767,label,8.3,WHITE,ha='center')
        for i, pid in enumerate(part):
            y=.72-i*.039
            if i%2==0: rect(f,left,y-.017,table_width,.034,LIGHT,LIGHT,.003)
            base=d.loc[(pid,'fusion')]; target=int(base.true)
            line(f,(bx[0]+bx[1])/2,y,pid,10.15,INK,'bold',ha='center')
            line(f,(bx[1]+bx[2])/2,y,f'{base.score:.0f}点・{CLASSES[target]}',9.6,INK,ha='center')
            for m,mode in enumerate(MODES):
                r=d.loc[(pid,mode)]; pred=int(r.pred)
                x0,x1=bx[m+2:m+4]; ww=(x1-x0)/3
                for k,v in enumerate(r[PROBABILITY_COLUMNS]):
                    x=x0+(k+.5)*ww
                    if pred==k:
                        fill,color=(TEAL_BG,TEAL) if pred==target else (RED_BG,RED)
                        rect(f,x-ww*.43,y-.012,ww*.86,.024,fill,fill,.004)
                    else: color=MUTED
                    line(f,x,y,f'{100*v:.1f}',10.35,color,'bold' if pred==k else 'regular',ha='center')
            for xx in bx[1:-1]:
                f.add_artist(plt.Line2D([xx,xx],[y-.017,y+.017],transform=f.transFigure,color=LINE,linewidth=.52))

    rect(f,.037,.090,.927,.079,TEAL_BG,TEAL_BG,.008)
    line(f,.054,.130,'正解人数',12.4,TEAL,'bold')
    for xx,label,n in zip([.183,.456,.708],MODE_LABELS,n_ok):
        line(f,xx,.13,f'{label}　{n}/28名（{n/28:.1%}）',14,INK,'bold')
    line(f,.037,.054,'各人を1名ずつ学習から外して推定。音声は従来3特徴を使用。丸めにより各方式の合計が100.0%にならない場合がある。',10.5,MUTED)
    f.savefig(dest,dpi=200,facecolor=WHITE)
    plt.close(f)
    print(dest)


if __name__=='__main__':
    main()
