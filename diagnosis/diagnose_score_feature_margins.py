"""Separate a feature's direct LR effect from changing the learned classifier."""
from pathlib import Path
import json

import search_score_features_classifiers as s
from search_score_features_classifiers import np,pd,write,EDGES,ex
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

OUT=s.HERE/'scoring_feature_margin_diagnostics'
MODELS=['uniform','linear','inverse']
CHECKS=['活動区間のスペクトル変化量（補正前）','活動区間のスペクトル変化量（基準補正）',
        '長いポーズ後2秒の活動割合（補正前）','連続発話時間中央値（補正前）']


def main():
    if OUT.exists():raise FileExistsError(OUT)
    d=s.Study((('LR',.1),),MODELS)
    base=d.cols['fusion']
    rows=[]; group=[]; aid=[]
    for i in range(28):
        tr=[k for k in range(28) if k!=i];te=[i]
        x,_,_,scores=d.prepared(tr)
        ids=d.d.rows(tr);test=d.nh[i];who=d.d.who[ids]
        for method,score in scores.items():
            y=np.searchsorted(EDGES,np.round(score,10),side='right')
            c=np.bincount(y[who],minlength=3);p=np.flatnonzero(c)
            w=len(who)/(len(p)*c[y[who]])
            clf=ex.classifier(.1,None).fit(x[ids][:,base],y[who],sample_weight=w)
            pr=np.zeros((6,3));pr[:,clf.classes_]=clf.predict_proba(x[test][:,base])
            p0=s.aggregate(pr)[0]
            for name in CHECKS:
                k=d.names.index(name); cols=[*base,k]
                m=ex.classifier(.1,None).fit(x[ids][:,cols],y[who],sample_weight=w)
                a=x[test][:,cols]; neutral=a.copy();neutral[:,-1]=0
                given=np.zeros((6,3)); zero=given.copy()
                given[:,m.classes_]=m.predict_proba(a);zero[:,m.classes_]=m.predict_proba(neutral)
                p1=s.aggregate(given)[0];pnull=s.aggregate(zero)[0]
                iy=int(y[i]);zz=list(set(range(3))-{iy})
                margin=lambda v:float(v[iy]-v[zz].max())
                rows.append(dict(method=method,person=d.d.ids[i],true=iy,feature=name,
                    base_pred=int(p0.argmax()),added_pred=int(p1.argmax()),within_added_model_neutral_pred=int(pnull.argmax()),
                    base_margin=margin(p0),added_margin=margin(p1),within_added_model_neutral_margin=margin(pnull),
                    actual_value_contribution=margin(p1)-margin(pnull),refitted_model_contribution=margin(pnull)-margin(p0),
                    mean_standardized_feature_value=float(a[:,-1].mean()),
                    middle_minus_low_change=float((p1[1]-p1[0])-(pnull[1]-pnull[0]))))
    train=np.arange(28)
    _,mean,_,scores=d.prepared(train)
    for method,score in scores.items():
        classes=np.searchsorted(EDGES,np.round(score,10),side='right')
        for k in [*base,*[d.names.index(x) for x in CHECKS]]:
            v=mean[:,k]
            rho=s.rankcorr(v,score,16)
            for c in range(3):
                vv=v[(classes==c)&np.isfinite(v)]
                group.append(dict(method=method,feature=d.names[k],class_code=c,n=len(vv),median=np.median(vv)))
            for low,high in [(0,1),(1,2)]:
                valid=np.isfinite(v)&np.isin(classes,[low,high])
                auc=roc_auc_score(classes[valid]==high,np.sign(rho)*v[valid])
                aid.append(dict(method=method,feature=d.names[k],low_class=low,high_class=high,auc_direction_from_same_data=auc,
                                rho_continuous=rho,n=int(valid.sum())))
    OUT.mkdir(parents=True)
    write(OUT,'統合モデルの特徴寄与.csv',rows);write(OUT,'クラス別の特徴中央値.csv',group)
    write(OUT,'クラス間の重なり.csv',aid)
    (OUT/'検証.json').write_text(json.dumps(dict(caveat='Selected feature diagnostics, not model redesign. Neutralization feeds training-centered zero and redoes pooled weights; not a causal effect or independent validation.'),ensure_ascii=False))
    print('paired margin diagnostics',len(rows))


if __name__=='__main__':main()
