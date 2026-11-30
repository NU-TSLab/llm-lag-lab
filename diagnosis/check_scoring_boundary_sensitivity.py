"""One-at-a-time score boundary sensitivity, without selecting new thresholds."""
import json

import search_score_features_classifiers as s
from search_score_features_classifiers import np,pd,write,EDGES

OUT=s.HERE/'scoring_candidate_boundary_sensitivity'
F='活動区間のスペクトル変化量（補正前）'
BASE=tuple(EDGES)
ALL=[BASE]+[tuple(b+off if j==i else b for j,b in enumerate(BASE)) for i in range(2) for off in (-4,-2,2,4)]


def main():
    if OUT.exists():raise FileExistsError(OUT)
    study=s.Study((('LR',.1),('kNN',11)),['uniform','linear']);d=study.d
    j=study.names.index(F)
    rows=[]
    for i in range(28):
        tr=[k for k in range(28) if k!=i];ti=d.rows(tr);te=d.person_rows[i];owner=d.who[ti]
        study.fold_sources.clear();mat,_,_,scores=study.prepared(tr)
        for m in study.methods:
            if m=='uniform':variants=[('従来',[0,1],'LR',.1),('候補',[0,1],'kNN',11)]
            else:variants=[('従来',list(range(5)),'LR',.1),('候補',[*range(5),j],'LR',.1)]
            score=scores[m];canonical=np.searchsorted(EDGES,np.round(score,10),side='right')
            for cut in ALL:
                y=np.searchsorted(cut,np.round(score,10),side='right');n=np.bincount(y[owner],minlength=3)
                cl=np.flatnonzero(n);w=len(owner)/(len(cl)*n[y[owner]])
                for kind,cols,alg,par in variants:
                    z=s.classify(alg,par,mat[ti][:,cols],mat[te][:,cols],y[owner],score[owner],w,cl,n)[0][0]
                    rows.append(dict(method=m,person=d.ids[i],lower=cut[0],higher=cut[1],model=kind,truth=int(y[i]),
                                     original_truth=int(canonical[i]),pred=int(z.argmax())))
    df=pd.DataFrame(rows);res=[]
    for (m,lo,hi),f in df.groupby(['method','lower','higher'],sort=False):
        a=f[f.model.eq('従来')].set_index('person');b=f[f.model.eq('候補')].set_index('person').loc[a.index]
        assert a.truth.equals(b.truth)
        fa,ba,na,c0,ra=s.values(a.truth.to_numpy(),a.pred.to_numpy());fb,bb,nb,c1,rb=s.values(b.truth.to_numpy(),b.pred.to_numpy());
        res.append(dict(method=m,lower=lo,higher=hi,correct_before=na,correct_after=nb,delta=nb-na,
                        mid_before=int(c0[1,1]),mid_after=int(c1[1,1]),mid_n=int(c0[1].sum()),
                        macro_before=fa,macro_after=fb,uar_before=ba,uar_after=bb,
                        changed_labels=int(a.truth.ne(a.original_truth).sum()),cm_before=json.dumps(c0.tolist()),cm_after=json.dumps(c1.tolist())))
    tab=pd.DataFrame(res)
    assert tuple(tab.query('method=="uniform" and lower==36 and higher==56')[['correct_before','correct_after']].iloc[0])==(14,19)
    assert tuple(tab.query('method=="linear" and lower==36 and higher==56')[['correct_before','correct_after']].iloc[0])==(20,24)
    OUT.mkdir();write(OUT,'点数境界を動かした比較.csv',tab);write(OUT,'個人別予測.csv',df)
    (OUT/'検証.json').write_text(json.dumps(dict(note='One threshold at a time; both candidates use the same thresholds; score calibration is unchanged. Not threshold optimization.'),ensure_ascii=False))


if __name__=='__main__':main()
