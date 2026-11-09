"""Exact fixed-model explanations + retrained ablations, existing participant splits."""
from pathlib import Path
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import sys,json,itertools,math,hashlib,importlib.util
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
legacy_spec=importlib.util.spec_from_file_location('legacy_diagnostics_for_gain',ROOT/'20261029/six_step_diagnostics/analyze.py')
a=importlib.util.module_from_spec(legacy_spec);legacy_spec.loader.exec_module(a)
F=list(a.r.F);LABELS=list(a.m.LABELS)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(rows,name):pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def dump(x,name):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def aggregate(p):return a.m.aggregate(p)
def weights(p):
    s=np.sort(p,axis=1);w=np.maximum(s[:,-1]-s[:,-2],.05);return w/w.sum()
def pred(p):return LABELS[int(np.argmax(p))]
def outcome(truth,t,f):
    return 'correct_kept' if t==truth and f==truth else 'rescued' if f==truth else 'harmed' if t==truth else 'both_wrong'

def main():
    a.r.init();G=a.r.G;v,_=a.r.features(a.WIN)
    person=[];answer=[];coef=[];ablation=[];omit=[];validation_errors=[]
    masks=list(range(8));parts={mask:[j for j in range(3) if mask&(1<<j)] for mask in masks}
    perm_inputs=[]
    for fold,(ev,tr,te,groups) in enumerate(G['folds']):
        assert not set(G['who'][tr])&set(G['who'][te])
        x=a.r.prep(v,tr);xt=G['text'];xf=np.c_[xt,x]
        models={};probs={}
        for mask in masks:
            use=np.c_[xt,x[:,parts[mask]]] if parts[mask] else xt
            model=a.m.classifier().fit(use[tr],G['y'][tr]);models[mask]=model;probs[mask]=a.m.probabilities(model,use[te])
        tm=models[0];fm=models[7];lr=fm.named_steps['logisticregression'];order=[list(lr.classes_).index(k) for k in LABELS]
        z=fm[:-1].transform(xf[te]);cf={}
        for mask in masks:
            zz=z.copy()
            for j in range(3):
                if j not in parts[mask]:zz[:,j+2]=0
            cf[mask]=lr.predict_proba(zz)[:,order]
        assert np.allclose(cf[7],probs[7],atol=1e-12)
        for row_index,k in enumerate(te):
            pid=G['who'][k];q=G['q'][k]
            for label,index in zip(LABELS,order):
                coef.append(dict(evaluation=ev,fold=fold,held_out=';'.join(sorted(set(G['who'][te]))),class_label=label,
                    intercept=float(lr.intercept_[index]),**{name:float(lr.coef_[index,j]) for j,name in enumerate(['sentence_score','vocabulary_score']+F)})) if row_index==0 else None
        for pi,ix in groups:
            pid=G['ids'][pi];truth=G['yt'][pi];truth_i=LABELS.index(truth)
            tp=aggregate(probs[0][ix]);fp=aggregate(probs[7][ix]);p0=aggregate(cf[0][ix]);cfs={mask:aggregate(cf[mask][ix]) for mask in masks}
            rival=max([j for j in range(3) if j!=truth_i],key=lambda j:fp[j])
            margin=lambda p:float(p[truth_i]-p[rival])
            sh=[]
            for j in range(3):
                value=0.
                for mask in masks:
                    if mask&(1<<j):continue
                    size=len(parts[mask]);w=math.factorial(size)*math.factorial(2-size)/math.factorial(3)
                    value+=w*(margin(cfs[mask|(1<<j)])-margin(cfs[mask]))
                sh.append(value)
            assert np.isclose(sum(sh),margin(fp)-margin(p0),atol=1e-12)
            assert np.isclose(margin(tp)+(margin(p0)-margin(tp))+sum(sh),margin(fp),atol=1e-12)
            wt=weights(probs[0][ix]);wf=weights(probs[7][ix]);fixedwt=np.average(probs[7][ix],axis=0,weights=wt)
            row=dict(evaluation=ev,participant_id=pid,cohort=G['d'].iloc[te[ix[0]]].cohort,truth=truth,
                text=pred(tp),fusion=pred(fp),group=outcome(truth,pred(tp),pred(fp)),rival_class=LABELS[rival],
                median_audio_reference_prediction=pred(p0),text_margin=margin(tp),fusion_margin=margin(fp),
                refit_and_reference_shift=margin(p0)-margin(tp),direct_audio_margin_shift=margin(fp)-margin(p0),
                **{f'shap_{f}':float(sh[j]) for j,f in enumerate(F)},
                fusion_with_text_weights_prediction=pred(fixedwt),aggregation_margin_shift=margin(fp)-margin(fixedwt),
                max_fusion_answer_weight=float(wf.max()),effective_answers=float(1/(wf@wf)),
                audio_values_necessary_for_rescue=bool(pred(fp)==truth and pred(tp)!=truth and pred(p0)!=truth),
                direct_audio_overturns_correct_reference=bool(pred(fp)!=truth and pred(p0)==truth))
            for name,p in [('text',tp),('fusion',fp),('reference',p0)]:
                for j,label in enumerate(['low','mid','high']):row[f'p_{name}_{label}']=float(p[j])
            person.append(row)
            for mask in masks:
                p=aggregate(probs[mask][ix]);ablation.append(dict(evaluation=ev,participant_id=pid,truth=truth,mask=mask,
                    included_audio=';'.join(F[j] for j in parts[mask]),predicted=pred(p),p_low=p[0],p_mid=p[1],p_high=p[2]))
            om=[]
            for local_i,k in enumerate(te[ix]):
                # Exact answer-level logit support for truth vs the fixed strongest wrong fusion class.
                ii=ix[local_i];difference=lr.coef_[order[truth_i]]-lr.coef_[order[rival]]
                contrib=difference*z[ii];intercept=lr.intercept_[order[truth_i]]-lr.intercept_[order[rival]]
                logits=lr.decision_function(z[ii:ii+1])[0]
                assert np.isclose(contrib.sum()+intercept,logits[order[truth_i]]-logits[order[rival]],atol=1e-12)
                ar=dict(evaluation=ev,participant_id=pid,question_id=G['q'][k],truth=truth,rival_class=LABELS[rival],
                    text_prediction=pred(probs[0][ii]),fusion_prediction=pred(probs[7][ii]),
                    text_weight=float(wt[local_i]),fusion_weight=float(wf[local_i]),
                    intercept_contribution=float(intercept),truth_minus_rival_logit=float(contrib.sum()+intercept),
                    **{f'logit_{f}':float(contrib[j]) for j,f in enumerate(['sentence_score','vocabulary_score']+F)},
                    **{f'corrected_{f}':float(x[k,j]) for j,f in enumerate(F)})
                answer.append(ar)
                keep=np.arange(6)!=local_i;pt=aggregate(probs[0][ix][keep]);pf=aggregate(probs[7][ix][keep])
                omit.append(dict(evaluation=ev,participant_id=pid,question_omitted=G['q'][k],truth=truth,
                    text_prediction=pred(pt),fusion_prediction=pred(pf),text_flip=pred(pt)!=pred(tp),fusion_flip=pred(pf)!=pred(fp)))
        if ev=='all28_LOPO':
            perm_inputs.append(dict(tr=tr,te=te,text_train=tm[:-1].transform(xt[tr]),text_test=tm[:-1].transform(xt[te]),
                fusion_train=fm[:-1].transform(xf[tr]),fusion_test=z))
    p=pd.DataFrame(person);ans=pd.DataFrame(answer);om=pd.DataFrame(omit);abl=pd.DataFrame(ablation)
    expected={'old20_LOPO':(9,17),'all28_LOPO':(14,23),'old20_to_new8':(6,4)}
    for ev,(nt,nf) in expected.items():
        g=p[p.evaluation==ev];assert (g.text==g.truth).sum()==nt and (g.fusion==g.truth).sum()==nf
    # Existing content labels and nonanswer flags are context, never training targets here.
    content=pd.read_csv(ROOT/'20261023/oral_answer_content_audit/content_ratings_168.csv')
    flags=pd.read_csv(ROOT/'20261022/evidence_based_improvement/nonanswer_exclusion_flags.csv')
    ans=ans.merge(content[['participant_id','question_id','content_label','review','reason']],on=['participant_id','question_id'],validate='many_to_one')
    ans=ans.merge(flags[['participant_id','question_id','strict_noanswer']],on=['participant_id','question_id'],validate='many_to_one')
    context=content.groupby('participant_id').content_label.value_counts().unstack(fill_value=0).reindex(columns=LABELS,fill_value=0)
    for label in LABELS:p[f'content_ai_{label}_count']=p.participant_id.map(context[label])
    p['strict_noanswer_count']=p.participant_id.map(flags.groupby('participant_id').strict_noanswer.sum())
    p['fusion_leave_one_out_flips']=p.apply(lambda r:int(om[(om.evaluation==r.evaluation)&(om.participant_id==r.participant_id)].fusion_flip.sum()),axis=1)
    save(p,'participant_explanations.csv');save(ans,'answer_logit_and_weights.csv');save(coef,'fold_fusion_coefficients.csv')
    save(om,'leave_one_answer_out.csv');save(abl,'ablation_predictions.csv')
    metrics=[]
    for (ev,mask),g in abl.groupby(['evaluation','mask']):metrics.append(dict(evaluation=ev,mask=int(mask),included_audio=g.included_audio.iloc[0],**a.metrics(g.truth,g.predicted)))
    save(metrics,'ablation_metrics.csv')
    summary=[]
    for (ev,group),g in p.groupby(['evaluation','group']):
        summary.append(dict(evaluation=ev,group=group,n=len(g),
            audio_necessary_for_rescue=int(g.audio_values_necessary_for_rescue.sum()),
            reference_correct_overturned=int(g.direct_audio_overturns_correct_reference.sum()),
            median_direct_audio_shift=float(g.direct_audio_margin_shift.median()),
            median_refit_shift=float(g.refit_and_reference_shift.median()),
            median_max_answer_weight=float(g.max_fusion_answer_weight.median()),
            n_people_with_omission_flip=int((g.fusion_leave_one_out_flips>0).sum())))
    save(summary,'group_summary.csv')
    np.savez_compressed(OUT/'permutation_input_cache.npz',**{f'{i}_{k}':v for i,fold in enumerate(perm_inputs) for k,v in fold.items()})
    save(G['d'][['participant_id','question_id','cohort','true_label']],'permutation_metadata.csv')
    dump(dict(feature_order=F,scopes=list(expected),counts_reproduced=True,all_folds_participant_disjoint=True,
        exact_shapley_additivity_verified=True,exact_logit_additivity_verified=True,subset_cf_full_probability_reproduced=True,
        source_code_sha256=sha(Path(__file__)),source_features_sha256=sha(a.r.OUT/'input_snapshot.csv'),
        selected_setting_prior_data_exploration=True,independent_new_participants=False,
        counterfactual_reference='Training median in scaled fusion audio columns; not removal of audio from training; not psychological intervention.'),'validation.json')
    print(pd.DataFrame(summary).to_string(index=False));print(pd.DataFrame(metrics)[['evaluation','mask','correct','n']].to_string(index=False))
if __name__=='__main__':main()
