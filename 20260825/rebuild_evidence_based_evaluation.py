#!/usr/bin/env python3
"""恣意的100%モデルを、固定LOPOアンサンブルとNested conformalで監査する。"""
from __future__ import annotations
import csv, json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import evaluate_artificial_audio_augmentation as base

L=base.LABELS
SPECS=[('none','mean','text2_audio','svm_0.1'),('none','mean','audio','svm_0.1'),('none','median','text2_audio','ridge_1.0')]

def vote_predict(train,test):
    votes=[base.fit_predict(train,test,s) for s in SPECS]
    c=Counter(votes); pred=max(L,key=lambda z:(c[z],-L.index(z)))
    return pred,votes,{z:c[z]/len(votes) for z in L}

def metric(y,p):
    return {'correct':int(sum(a==b for a,b in zip(y,p))),'total':len(y),'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=L,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y,p,labels=L).tolist()}

def quantile_higher(scores,alpha):
    # Split-conformal finite-sample correction ceil((n+1)(1-alpha))/n.
    n=len(scores);rank=min(n,max(1,math.ceil((n+1)*(1-alpha))))
    return float(np.sort(scores)[rank-1])

def wilson(k,n,z=1.959963984540054):
    p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [c-h,c+h]

def main():
    data=base.load_data(); rows=[]
    alphas=[.10,.20,.30]
    conformal={a:{'covered':[],'sizes':[],'singleton_correct':[]} for a in alphas}
    y=[];p=[]
    for i,test in enumerate(data):
        train=[r for j,r in enumerate(data) if j!=i]
        pred,votes,prob=vote_predict(train,test);y.append(test['true_label']);p.append(pred)
        # 外側testを見ず、外側train内のLOPO予測だけで較正スコアを作る。
        cal=[]
        for j,ct in enumerate(train):
            inner=[r for k,r in enumerate(train) if k!=j]
            _,_,cp=vote_predict(inner,ct);cal.append(1-cp[ct['true_label']])
        item={'participant_id':test['participant_id'],'true_label':test['true_label'],'point_prediction':pred,'point_correct':pred==test['true_label'],'votes':'|'.join(votes)}
        for a in alphas:
            q=quantile_higher(cal,a);ps=[z for z in L if 1-prob[z] <= q+1e-12]
            covered=test['true_label'] in ps;single=(len(ps)==1)
            conformal[a]['covered'].append(covered);conformal[a]['sizes'].append(len(ps));conformal[a]['singleton_correct'].append(bool(single and covered))
            item[f'set_alpha_{a:.2f}']='|'.join(ps);item[f'covered_alpha_{a:.2f}']=covered;item[f'calibration_q_alpha_{a:.2f}']=q
        rows.append(item)
    point=metric(y,p);point['wilson_95_ci']=wilson(point['correct'],point['total'])
    cs={}
    for a,d in conformal.items():
        single=sum(s==1 for s in d['sizes']);correct=sum(d['singleton_correct'])
        cs[str(a)]={'target_coverage':1-a,'empirical_coverage':sum(d['covered'])/len(data),'average_set_size':float(np.mean(d['sizes'])),'singleton_count':single,'singleton_coverage':single/len(data),'singleton_accuracy':(correct/single if single else None)}
    report={
      'protocol':'outer participant LOPO; outer participant label never used for fitting, calibration, threshold selection, or acceptance',
      'privacy':'local-only; no research data sent to external API/LLM/cloud',
      'locked_model':'three fixed models, majority vote; no participant-specific exceptions; no response-count feature; no post-hoc outlier deletion',
      'point_prediction':point,
      'nested_conformal_prediction_sets':cs,
      'interpretation':'Conformal sets quantify uncertainty; singleton-only automation trades coverage for reliability. Empirical results on n=20 are estimates, not absolute guarantees.'}
    with (HERE/'evidence_based_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (HERE/'evidence_based_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
