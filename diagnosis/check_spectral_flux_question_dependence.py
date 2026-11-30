"""Assess dependence of the fixed spectral-flux effect on one oral question."""
import json
from pathlib import Path

import search_score_features_classifiers as s
from search_score_features_classifiers import EDGES, ex, np, pd, write

OUT=Path(__file__).resolve().parent/'scoring_spectral_question_dependence'
NAME='活動区間のスペクトル変化量（補正前）'


def pool(probs):
    z=np.sort(probs,axis=-1)
    weight=np.maximum(z[:,-1]-z[:,-2],.05)
    return weight@probs/weight.sum()


def main():
    if OUT.exists():raise FileExistsError(OUT)
    study=s.Study((('LR',.1),),['uniform','linear']);d=study.d
    j=study.names.index(NAME);raw=study.sources[j];audio_j=study.sources[11:37].index(raw)
    old=d.old.tolist();new=d.new.tolist()
    jobs=[('LOPO',[k for k in range(28) if k!=i],[i]) for i in range(28)]+[('旧20→追加8',old,new)]
    rows=[];assoc=[]
    for scope,tr,te in jobs:
        study.fold_sources.clear()
        mat,_,_,targets=study.prepared(tr);idx=d.rows(tr);owner=d.who[idx]
        for method,scores in targets.items():
            y=np.searchsorted(EDGES,np.round(scores,10),side='right')
            count=np.bincount(y[owner],minlength=3);n_class=len(np.flatnonzero(count))
            w=len(owner)/(n_class*count[y[owner]])
            for model,cols in [('従来',list(range(5))),('スペクトル追加',[*range(5),j])]:
                m=ex.classifier(.1,None).fit(mat[idx][:,cols],y[owner],sample_weight=w)
                for i in te:
                    test=d.person_rows[i];questions=d.slots[test]
                    z=np.zeros((6,3));z[:,m.classes_]=m.predict_proba(mat[test][:,cols]);
                    assert len(np.unique(questions))==6
                    assert np.allclose(pool(z),s.aggregate(z)[0])
                    for omit in [-1,*range(6)]:
                        pred=int(pool(z[questions!=omit]).argmax())
                        rows.append(dict(scope=scope,method=method,model=model,participant=d.ids[i],
                                         omitted='全6問' if omit<0 else f'q{omit+1}',truth=int(y[i]),pred=pred))
    allidx=np.arange(28)
    for method,scores in study.calibrate(allidx).items():
        for q in range(6):
            idx=np.flatnonzero(d.slots==q);people=d.who[idx];assert len(people)==len(set(people))==28
            v=study.aud[idx,audio_j];u=scores[people]
            for cohort,ok in [('全28名',np.ones(28,dtype=bool)),('旧20名',d.cohort[people]=='old20'),('追加8名',d.cohort[people]=='new8')]:
                assoc.append(dict(method=method,question=f'q{q+1}',cohort=cohort,valid=int(np.isfinite(v[ok]).sum()),rho=s.rankcorr(v[ok],u[ok],5)))
    t=pd.DataFrame(rows);pair=[]
    for (scope,m,o),g in t.groupby(['scope','method','omitted'],sort=False):
        a=g[g.model.eq('従来')].set_index('participant');b=g[g.model.eq('スペクトル追加')].set_index('participant').loc[a.index]
        assert a.truth.equals(b.truth)
        prev=a.pred.eq(a.truth);after=b.pred.eq(b.truth);mid=a.truth.eq(1)
        pair.append(dict(scope=scope,method=m,omitted=o,n=len(a),old=int(prev.sum()),new=int(after.sum()),
                         old_mid=int(prev[mid].sum()),new_mid=int(after[mid].sum()),n_mid=int(mid.sum()),
                         improved=int((after&~prev).sum()),worsened=int((~after&prev).sum())))
    OUT.mkdir();write(OUT,'設問ごとの順位相関.csv',assoc);write(OUT,'1問ずつ外したときの比較.csv',pair)
    write(OUT,'1問ずつ外した個別予測.csv',t)
    (OUT/'検証.json').write_text(json.dumps(dict(note='Omit only at aggregation; fitting, grading, measurement and per-answer predictions remain fixed. Question correlations are descriptive and use all available participants.'),ensure_ascii=False))


if __name__=='__main__':main()
