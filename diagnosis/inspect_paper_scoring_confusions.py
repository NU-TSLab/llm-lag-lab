"""Reproduce the frozen-model LOPO comparison and audit shifts due to score calibration."""
from functools import lru_cache
from math import comb
from pathlib import Path
import json

from compare_paper_scoring_lopo import METHODS, MODELS, LABELS, SOURCE, OUT as SRC, calibrate
from run import Data, ex, np, pd, write
from make_weekly_progress_figures import BLUE, INK, MUTED, TEAL, WHITE, line, plt
from matplotlib.colors import LinearSegmentedColormap

OUT=Path(__file__).resolve().parent/'paper_scoring_confusions_and_shifts'
SCOPE='train27_only'
MAPPING=dict(text='text',audio3='audio',fusion3='fusion')
SHORT=['均一4点','逆数配点','均一と逆数の半々','不正解率で加点','易・標準・難の3段階','不正解率＋識別力','正則化2PL IRT']


def confusion_fig(g,model):
    f=plt.figure(figsize=(14,9),facecolor=WHITE)
    line(f,.038,.942,'採点方式別の比較｜28名LOPO',12,TEAL,'bold')
    line(f,.038,.881,MODELS[model]+'の混同行列',27,INK,'bold')
    line(f,.038,.819,'行＝採点による正解／列＝モデルの予測。各回、評価者を除く27名から採点条件を決定。',12,MUTED)
    for i,m in enumerate(METHODS):
        x=.076+.227*(i%4);y=.519-.351*(i//4);row=g[(g.method==m)&(g.model==model)].iloc[0]
        c=np.array(json.loads(row.confusion_matrix));assert c.sum()==28 and c.trace()==row.correct
        ax=f.add_axes([x,y,.163,.225]);rates=c/c.sum(1,keepdims=True)
        hue=TEAL if i==0 else BLUE
        ax.imshow(rates,cmap=LinearSegmentedColormap.from_list('scale',['#f1f5f9',hue]),vmin=0,vmax=1)
        for j,k in np.ndindex(c.shape):
            ax.text(k,j,str(c[j,k]),ha='center',va='center',fontsize=15,color=WHITE if rates[j,k]>.58 else INK,
                    weight='bold' if j==k else 'normal')
        ax.set(xticks=range(3),yticks=range(3),xticklabels=LABELS,yticklabels=LABELS)
        ax.tick_params(length=0,labelcolor=MUTED,labelsize=11,pad=5);ax.spines[:].set_visible(False)
        line(f,x+.0815,y+.253,SHORT[i],12,hue,'bold',ha='center')
        line(f,x+.0815,y-.072,f'正解 {row.correct}/28名  •  中 {row.mid_correct}/{row.mid_n}名',10,INK,ha='center')
    line(f,.754,.351,'図の見方',13,TEAL,'bold')
    line(f,.754,.277,'数字は人数。色は同じ正解クラスの\n中での予測の割合を表す。',10.8,MUTED)
    line(f,.754,.183,'採点方式によって正解のクラスが\n変わるため、行の人数も変わる。',10.8,MUTED)
    line(f,.039,.038,'音声・テキストの特徴量、分類器（ロジスティック回帰）、6回答の集約方法は共通。',10,MUTED)
    nm={'text':'テキストのみ','audio3':'音声のみ','fusion3':'テキストと音声'}[model]
    for ext in ['png','pdf']:f.savefig(OUT/f'採点7方式_混同行列_{nm}.{ext}',dpi=210,facecolor=WHITE)
    plt.close(f)


def main():
    if OUT.exists():raise FileExistsError(OUT)
    p=pd.read_csv(SRC/'LOPO被験者別予測.csv').query('scope==@SCOPE').copy()
    g=pd.read_csv(SRC/'LOPO評価結果.csv').query('scope==@SCOPE').copy()
    scores=pd.read_csv(SRC/'全28名の方式別得点.csv').query('scope==@SCOPE').copy()
    cols=['method','participant_id'];p=p.merge(scores[cols+['score','label_code']],on=cols,validate='many_to_one')
    assert p.truth.eq(p.label_code).all() and len(p)==3*7*28
    a=Data();bits=pd.read_csv(SOURCE/'正誤行列_匿名.csv').set_index('participant_id').loc[a.ids].to_numpy(float)
    assert np.array_equal(bits.sum(1)*4,a.scores)
    changes=[];summ=[];move=[];decomp=[];items=[];matrows=[]
    for (m,k),d in p.groupby(['method','model']):
        c=np.bincount(3*d.truth+d.pred,minlength=9).reshape(3,3)
        assert np.array_equal(c,json.loads(g[(g.method==m)&(g.model==k)].iloc[0].confusion_matrix))
        matrows.extend(dict(採点方式=METHODS[m],入力=MODELS[k],正解=LABELS[j],**{f'予測{LABELS[z]}':int(c[j,z]) for z in range(3)}) for j in range(3))
    for person in a.ids:
        for model in MODELS:
            d=p[(p.participant_id==person)&(p.model==model)].set_index('method').loc[list(METHODS)]
            before=d.loc['uniform'];tr_span=int(d.truth.max()-d.truth.min());pred_span=int(d.pred.max()-d.pred.min())
            summ.append(dict(被験者=person,入力=MODELS[model],予測が変化した方式数=int(d.pred.ne(before.pred).sum()),
                             正解が変化した方式数=int(d.truth.ne(before.truth).sum()),予測の最大幅=pred_span,正解の最大幅=tr_span,
                             **{f'{SHORT[i]}の予測':LABELS[z] for i,z in enumerate(d.pred)},
                             **{f'{SHORT[i]}の正解':LABELS[z] for i,z in enumerate(d.truth)}))
            for m,row in d.iterrows():
                cats=['変化なし','予測のみ','正解のみ','両方']
                state=cats[int(row.pred!=before.pred)+2*int(row.truth!=before.truth)]
                changes.append(dict(被験者=person,入力=MODELS[model],方式=SHORT[list(METHODS).index(m)],
                    得点=row.score,正解=LABELS[int(row.truth)],予測=LABELS[int(row.pred)],分類結果の変化=state,
                    低のスコア=row.p_low,中のスコア=row.p_mid,高のスコア=row.p_high,
                    学習低=row.train_low,学習中=row.train_mid,学習高=row.train_high,正解判定=bool(row.truth==row.pred)))
    for i,person in enumerate(a.ids):
        tr=np.delete(np.arange(len(a.ids)),i);idx=a.rows(tr);tt=a.person_rows[i];own=a.who[idx]
        sv,cls,w,pp,*_=calibrate(bits,tr);old=cls['uniform']
        for m in METHODS:
            if m=='uniform':continue
            new=cls[m];people=tr[old[tr]!=new[tr]]
            assert np.isclose(sv[m][i],scores[(scores.method==m)&(scores.participant_id==person)].iloc[0].score)
            for j in people:
                move.append(dict(評価対象=person,方式=METHODS[m],変わった学習者=a.ids[j],旧クラス=LABELS[old[j]],新クラス=LABELS[new[j]],
                                 均一点=sv['uniform'][j],再採点=sv[m][j]))
            if m in w:
                for j in np.flatnonzero(bits[i]):
                    items.append(dict(評価対象=person,方式=METHODS[m],筆記設問=int(j+1),学習27名実正答人数=int(bits[tr,j].sum()),
                        学習27名平滑化正答率=pp[j],従来配点=w['uniform'][j],新配点=w[m][j],得点への加減=w[m][j]-w['uniform'][j]))
                assert np.isclose(((w[m]-w['uniform'])*bits[i]).sum(),sv[m][i]-sv['uniform'][i])
            for model in MODELS:
                same=p[(p.participant_id==person)&(p.model==model)].set_index('method');base=same.loc['uniform'];alt=same.loc[m]
                if base.pred==alt.pred:continue
                M=a.matrix(tuple(tr.tolist()),MAPPING[model]);old_vote=int(base.pred);new_vote=int(alt.pred)
                def weights(y):
                    n=np.bincount(y,minlength=3);return len(y)/(np.count_nonzero(n)*n[y])
                yi=old[own];yj=new[own];wi=weights(yi);wj=weights(yj)
                def result(y,z):
                    model=ex.classifier(.1,None).fit(M[idx],y,sample_weight=z)
                    proba=np.zeros((len(tt),3));proba[:,model.classes_]=model.predict_proba(M[tt])
                    return ex.pool(proba,[0,1,2])['three']
                q00,q10,q01,q11=[result(y,z) for y,z in [(yi,wi),(yj,wi),(yi,wj),(yj,wj)]]
                for q,r in [(q00,base),(q11,alt)]:assert np.allclose(q,r[['p_low','p_mid','p_high']].to_numpy(float),atol=1e-9)
                margin=lambda q:float(q[new_vote]-q[old_vote]);x0,x1,x2,x3=map(margin,[q00,q10,q01,q11]);
                # Attribution of training relabelings, including weight recomputation for each subset.
                contributions={}
                if len(people)<=12 and (person in ('P028','P022','P027','P005','P023') and model=='fusion3' or
                                           (person,model) in [('P004','text'),('P011','text'),('P012','audio3'),('P026','text')]):
                    @lru_cache(None)
                    def f(mask):
                        lab=old.copy();z=[j for k,j in enumerate(people) if mask>>k&1];lab[z]=new[z];row=lab[own]
                        return margin(result(row,weights(row)))
                    n=len(people)
                    for k,j in enumerate(people):
                        val=sum((f(h|(1<<k))-f(h))/(n*comb(n-1,h.bit_count())) for h in range(1<<n) if not h>>k&1)
                        contributions[a.ids[j]]=val
                    assert np.isclose(sum(contributions.values()),x3-x0)
                decomp.append(dict(評価対象=person,入力=MODELS[model],方式=METHODS[m],従来予測=LABELS[old_vote],新予測=LABELS[new_vote],
                    学習ラベルが変わった人数=len(people),**{'従来学習低':base.train_low,'従来学習中':base.train_mid,'従来学習高':base.train_high,
                    '変更後学習低':alt.train_low,'変更後学習中':alt.train_mid,'変更後学習高':alt.train_high},
                    従来の新旧スコア差=x0,学習ラベルだけ変更した差=x1,学習重みだけ変更した差=x2,両方変更した差=x3,
                    学習ラベルの寄与=0.5*((x1-x0)+(x3-x2)),学習重みの寄与=0.5*((x2-x0)+(x3-x1)),
                    学習者別寄与_重みも再計算=json.dumps(dict(sorted(contributions.items(),key=lambda k:-abs(k[1]))),ensure_ascii=False)))
        a.matrices.clear()
    OUT.mkdir();write(OUT,'21混同行列_人数.csv',matrows);write(OUT,'28名の正解と予測の推移.csv',changes)
    write(OUT,'変化の大きさ_被験者別.csv',summ);write(OUT,'各分割で変わった学習ラベル.csv',move)
    write(OUT,'再採点で予測が変化した理由_要因分け.csv',decomp);write(OUT,'正答した筆記設問の配点差_IRT除く.csv',items)
    for model in MODELS:confusion_fig(g,model)
    (OUT/'検証.json').write_text(json.dumps(dict(scope=SCOPE,people=28,matrices=len(g),prediction_changes_reproduced=len(decomp),
        caveat='The rate of answer-level label changes is not estimated; score decomposition relates to written grades and model mechanics, not causal effects in the population.'),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
