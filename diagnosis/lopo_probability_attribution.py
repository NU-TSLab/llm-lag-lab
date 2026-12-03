"""Explain every saved 28-person LOPO prediction without changing the fitted protocol."""
import argparse
import json
import math
from pathlib import Path

from run import HERE, Data, ex, np, pd, pool, write

TEXT = ['文章難易度', '専門語彙難易度']
AUDIO = ['発声待ち時間', '平均連続発話時間', '内部発話割合']
MODES = {'text': ('テキストのみ',TEXT), 'audio': ('音声のみ',AUDIO), 'fusion': ('統合型',TEXT+AUDIO)}
CLASSES = ['低','中','高']
P=['p_low','p_mid','p_high']


def shapley(v, n):
    """Exact Shapley values for all answer/class entries, in probability units."""
    phi=np.zeros((n,*v.shape[1:]))
    for j in range(n):
        b=1<<j
        for k in range(1<<n):
            if k&b: continue
            s=k.bit_count()
            phi[j]+=(v[k|b]-v[k])*math.factorial(s)*math.factorial(n-1-s)/math.factorial(n)
    assert np.allclose(v[0]+phi.sum(0),v[-1],atol=1e-12,rtol=0)
    return phi


def run(out):
    if out.exists(): raise FileExistsError(out)
    d=Data(); y=d.coarse[d.who]
    source=HERE/'tables/participant_predictions.csv'
    saved=pd.read_csv(source).query('scope=="lopo"').set_index(['model','participant_id'])
    prob_rows=[]; answer_rows=[]; margin_rows=[]; model_checks=[]
    for mode,(method,names) in MODES.items():
        n=len(names)
        for tr0,te0 in d.splits('all28'):
            person=te0[0]; pid=d.ids[person]; tr=d.rows(tr0); te=d.person_rows[person]
            yy=y[tr]; truth=int(d.coarse[person]); x=d.features(mode,tr)
            ref=saved.loc[(mode,pid)]
            assert len(te)==6 and not set(tr)&set(te) and truth==ref.true
            model=ex.classifier(.1,None).fit(x[tr],yy,sample_weight=len(tr)/(3*np.bincount(yy)[yy]))
            v=np.stack([model.predict_proba(np.where([(mask>>j)&1 for j in range(n)],x[te],0.)) for mask in range(1<<n)])
            pred,w=pool(v[-1]); equal=v[-1].mean(0)
            match=float(np.max(abs(pred-ref[P].to_numpy(float))))
            win=int(pred.argmax()); runner=int(np.argsort(pred)[-2]); unif=int(equal.argmax())
            assert match<1e-10 and win==ref.pred
            phi=shapley(v,n)
            base=v[0].mean(0); effect=phi.mean(1); weighted=np.einsum('j,ijk->ik',w,phi)
            agg=pred-equal
            assert np.allclose(pred,base+effect.sum(0)+agg,rtol=0,atol=1e-12)
            assert np.allclose(pred,base+weighted.sum(0),rtol=0,atol=1e-12)
            meta={'方式':method,'被験者':pid,'収集群':d.cohort[person], '筆記点':d.scores[person], '正解':CLASSES[truth],
                '判定':CLASSES[win],'正誤':'正解' if truth==win else '誤分類'}
            for k,label in enumerate(CLASSES):
                prob_rows.append(dict(**meta,クラス=label,最終確率パーセント=100*pred[k],学習中央値からの基準確率パーセント=100*base[k],
                    **{f'{name}_寄与ポイント':100*v0[k] for name,v0 in zip(names,effect)},
                    均等平均パーセント=100*equal[k],確信度加重の影響ポイント=100*agg[k],
                    **{f'{name}_寄与ポイント_実際の重み固定':100*v0[k] for name,v0 in zip(names,weighted)}))
            for k, row in enumerate(te):
                for c,lab in enumerate(CLASSES):
                    answer_rows.append(dict(**meta,設問=d.x.iloc[row].question_id,クラス=lab,
                        回答の予測確率パーセント=100*v[-1,k,c],回答の集約重みパーセント=100*w[k],
                        学習中央値からの基準確率パーセント=100*v[0,k,c],
                        **{f'{name}_モデル入力':x[row,j] for j,name in enumerate(names)},
                        **{f'{name}_回答確率への寄与ポイント':100*phi[j,k,c] for j,name in enumerate(names)}))
            for key,opp in [('次点比較',runner),('正解との差',truth)]:
                if win==opp:continue
                fe=100*(effect[:,win]-effect[:,opp]);fw=100*(weighted[:,win]-weighted[:,opp]); agg0=100*(agg[win]-agg[opp])
                ce=100*(base[win]-base[opp]); actual=100*(pred[win]-pred[opp]); assert abs(ce+fe.sum()+agg0-actual)<1e-10
                ii=int(fe.argmax()); iw=int(fw.argmax()); qg=w*(v[-1,:,win]-v[-1,:,opp]); qid=int(qg.argmax())
                margin_rows.append(dict(**meta,比較=key,比較先=CLASSES[opp],勝ったクラスの確率パーセント=100*pred[win],
                  比較先の確率パーセント=100*pred[opp],差ポイント=actual,中央値入力の差ポイント=ce,
                  **{f'{name}_寄与ポイント':val for name,val in zip(names,fe)},加重平均の影響ポイント=agg0,
                  **{f'{name}_寄与ポイント_実際の重み固定':val for name,val in zip(names,fw)},
                  最も判定を押した特徴=names[ii] if fe[ii]>0 else '正の特徴寄与なし',最大の特徴寄与ポイント=max(0.,fe[ii]),
                  最も判定を押した特徴_実際の重み固定=names[iw] if fw[iw]>0 else '正の特徴寄与なし',最大の特徴寄与ポイント_実際の重み固定=max(0.,fw[iw]),
                  均等平均の判定=CLASSES[unif],最終判定を最も押した設問=d.x.iloc[te[qid]].question_id,
                  同設問の重みパーセント=100*w[qid],同設問からの差ポイント=100*qg[qid],最大回答重みパーセント=100*w.max()))
            model_checks.append((mode,match))
    out.mkdir(parents=True)
    write(out,'被験者別_全クラスの予測確率と寄与.csv',prob_rows)
    write(out,'被験者別_判定を押した要因.csv',margin_rows)
    write(out,'回答別_予測確率と寄与・重み.csv',answer_rows)
    margins=pd.DataFrame(margin_rows).query('比較=="次点比較"')
    counts=margins.groupby(['方式','正誤','最も判定を押した特徴']).size().reset_index(name='人数')
    write(out,'正誤別_最も判定を押した特徴の人数.csv',counts)
    (out/'実行条件.json').write_text(json.dumps(dict(participant_count=len(d.ids),models=list(MODES),
        source=str(source.relative_to(HERE)),max_probability_difference=max(x[1] for x in model_checks),
        reference='All features set to zero in each fold after fitted RobustScaler: corresponding to training medians',
        attribution='Exact Shapley by substituting features per answer; aggregated feature effects use a uniform mean; actual-confidence aggregation effect is a separate additive term. Fixed-actual-weights contributions also included.',
        relative_reference='Attributions are differences from chosen reference, not causal effects on comprehension or evidence of defective recordings.'),ensure_ascii=False,indent=2))
    print(f'{len(model_checks)} predictions reproduced; maximum absolute error {max(x[1] for x in model_checks):.2g}')
    print(counts.to_string(index=False))


if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('--out',type=Path,default=HERE/'lopo_probability_attribution');run(args.parse_args().out)
