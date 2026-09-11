#!/usr/bin/env python3
"""Nested LOPO evaluation of a quantile-based text-uncertainty/audio-reliability gate."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluate_participant_text_audio_nested import (
    ROOT, OUT, LABELS, TEXT, AUDIO4, clf, aligned_prob, choose_c, metric, paired
)

UNCERTAIN_FRACTIONS=(.25,.5,.75,1.0)
RELIABLE_FRACTIONS=(.25,.5,.75,1.0)
ALPHAS=(.25,.5,.75,1.0)

def entropy(prob):
    return -np.sum(prob*np.log(np.clip(prob,1e-12,1)),axis=1)/np.log(prob.shape[1])

def margin(prob):
    ordered=np.sort(prob,axis=1)
    return ordered[:,-1]-ordered[:,-2]

def apply_gate(pt,pa,h_threshold,audio_margin_threshold,alpha):
    use=(entropy(pt)>=h_threshold)&(margin(pa)>=audio_margin_threshold)
    out=pt.copy();out[use]=(1-alpha)*pt[use]+alpha*pa[use]
    return out,use

def choose_gate(y,pt,pa):
    # 'never use audio' guarantees that inner selection can retain the text model.
    candidates=[{'kind':'text_only','h_threshold':2.,'audio_margin_threshold':2.,'alpha':0.,'prob':pt,'use':np.zeros(len(y),bool)}]
    h=entropy(pt);am=margin(pa)
    for uf in UNCERTAIN_FRACTIONS:
        ht=float(np.quantile(h,1-uf))
        for rf in RELIABLE_FRACTIONS:
            at=float(np.quantile(am,1-rf))
            for alpha in ALPHAS:
                prob,use=apply_gate(pt,pa,ht,at,alpha)
                candidates.append({'kind':'selective','uncertain_fraction':uf,'reliable_fraction':rf,'h_threshold':ht,'audio_margin_threshold':at,'alpha':alpha,'prob':prob,'use':use})
    best=None
    for c in candidates:
        pred=LABELS[c['prob'].argmax(1)];me=metric(y,pred);changes=int(np.sum(pred!=LABELS[pt.argmax(1)]))
        key=(me['macro_f1'],me['balanced_accuracy'],me['accuracy'],-changes,-c['alpha'])
        if best is None or key>best[0]:best=(key,c,me,changes)
    return best[1],best[2],best[3]

def main():
    score=pd.read_csv(ROOT/'score.csv',encoding='cp932').rename(columns={'参加者ID':'participant_id','テスト点数':'test_score','クラスタ':'true_label'})
    text=pd.read_csv(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv',encoding='utf-8-sig')[['participant_id','sentence_score','vocabulary_score']]
    audio=pd.read_csv(OUT/'refined_fluency_features_120.csv').groupby('participant_id')[AUDIO4].mean().reset_index()
    data=score.merge(text,on='participant_id',validate='one_to_one').merge(audio,on='participant_id',validate='one_to_one').sort_values('participant_id')
    rows=[];folds=[]
    for held in data.participant_id:
        tr=data[data.participant_id!=held];te=data[data.participant_id==held]
        ct,pti,yi,_=choose_c(tr,TEXT);ca,pai,ya,_=choose_c(tr,AUDIO4);assert np.array_equal(yi,ya)
        gate,inner,inner_changes=choose_gate(yi,pti,pai)
        tm=clf(ct).fit(tr[TEXT],tr.true_label);am=clf(ca).fit(tr[AUDIO4],tr.true_label)
        pt=aligned_prob(tm,te[TEXT]);pa=aligned_prob(am,te[AUDIO4])
        pf,use=apply_gate(pt,pa,gate['h_threshold'],gate['audio_margin_threshold'],gate['alpha'])
        for method,prob in [('text2',pt[0]),('selective_gate',pf[0])]:
            prediction=LABELS[prob.argmax()]
            rows.append({'method':method,'participant_id':held,'true_label':te.true_label.iloc[0],'prediction':prediction,'correct':prediction==te.true_label.iloc[0],**{f'prob_{c}':prob[i] for i,c in enumerate(LABELS)}})
        folds.append({'participant_id':held,'text_C':ct,'audio_C':ca,'gate_kind':gate['kind'],'normalized_entropy_threshold':gate['h_threshold'],'audio_margin_threshold':gate['audio_margin_threshold'],'audio_weight_alpha':gate['alpha'],'used_audio_outer':bool(use[0]),'inner_macro_f1':inner['macro_f1'],'inner_changed_predictions':inner_changes,'uncertain_fraction':gate.get('uncertain_fraction',0),'reliable_fraction':gate.get('reliable_fraction',0)})
    pred=pd.DataFrame(rows);pred.to_csv(OUT/'selective_gate_nested_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(folds).to_csv(OUT/'selective_gate_fold_parameters.csv',index=False,encoding='utf-8-sig')
    result={'definition':{'text_uncertainty':'normalized entropy >= training-inner quantile threshold','audio_reliability':'top-two audio probability margin >= training-inner quantile threshold','fallback':'text probability','fusion':'(1-alpha)*text + alpha*audio','no_audio_candidate':True},'metrics':{m:metric(g.true_label.to_numpy(),g.prediction.to_numpy()) for m,g in pred.groupby('method')},'comparison':paired(rows,'text2','selective_gate'),'outer_audio_use_count':int(pd.DataFrame(folds).used_audio_outer.sum()),'outer_text_only_fold_count':int((pd.DataFrame(folds).gate_kind=='text_only').sum())}
    (OUT/'selective_gate_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
