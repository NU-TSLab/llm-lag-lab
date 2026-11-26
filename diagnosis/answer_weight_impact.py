"""Keep all fitted predictions fixed; diagnose how answer pooling affects decisions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

HERE=Path(__file__).resolve().parent
AI=HERE.parent/'20261109/answer_label_independent_trial/outputs/run_ucqyxsb4/新規_回答内容ラベル168.csv'
QS=[f'q{j}' for j in range(1,7)]
COLS=['p_low','p_mid','p_high']
CL=['低','中','高']
KEYS=['scope','model','participant_id']
MODELS=['text','audio','fusion']


def csv(out,name,rows):
    pd.DataFrame(rows).to_csv(out/name,index=False,encoding='utf-8-sig')


def exclude(w,j):
    a=w.copy();a[j]=0
    return a/a.sum()


def run(out):
    folds=['lopo','old20_new8']
    a=pd.read_csv(HERE/'tables/answer_predictions.csv');a=a[a.model.isin(MODELS)&a.scope.isin(folds)]
    b=pd.read_csv(HERE/'tables/participant_predictions.csv');b=b[b.model.isin(MODELS)&b.scope.isin(folds)].set_index(KEYS)
    diag=pd.read_csv(HERE/'tables/answer_error_diagnostics_private.csv')
    labels=pd.read_csv(AI)[['participant_id','question_id','answer_label','review_required']].copy()
    labels['rating_source']='provisional_AI'
    manual=dict(zip(QS,['中','低','低','中','低','低']))
    pm=labels.participant_id.eq('P002')
    labels.loc[pm,'answer_label']=labels.loc[pm,'question_id'].map(manual)
    labels.loc[pm,'review_required']=False
    labels.loc[pm,'rating_source']='user_listening'
    assert len(labels)==168 and not labels.duplicated(['participant_id','question_id']).any()
    features=diag[['participant_id','question_id','duration_s','raw_internal_speech_ratio','raw_first_activity_s','raw_continuous_speech_s']]
    labels=labels.merge(features,on=['participant_id','question_id'],validate='one_to_one').set_index(['participant_id','question_id'])
    out.mkdir(parents=True,exist_ok=False)
    variants=[];scores=[];answer=[];seen=0;max_diff=0.
    uniform=np.repeat(1/6,6)
    for sk, rows in a.groupby(KEYS):
        g=rows.set_index('question_id').loc[QS];assert len(g)==6 and len(rows)==6
        actual=b.loc[sk];truth=int(actual.true);p=g[COLS].to_numpy();w=g.weight.to_numpy()
        sorted_p=np.sort(p,axis=1);w0=np.maximum(sorted_p[:,-1]-sorted_p[:,-2],.05);w0/=w0.sum()
        assert np.allclose(w,w0,atol=1e-12,rtol=0) and (p>=0).all() and np.allclose(p.sum(1),1)
        start=w@p;orig=int(start.argmax());assert orig==actual.pred
        max_diff=max(max_diff,float(abs(start-actual[COLS].to_numpy(float)).max()));seen+=1
        cohort=actual.cohort
        top=int(w.argmax())
        cap_q6=w*(1-min(w[-1],1/6))/(1-w[-1]);cap_q6[-1]=min(w[-1],1/6)
        choices={'confidence':w,'uniform':uniform,'cap_q6_at_one_sixth':cap_q6,
                 'drop_heaviest':exclude(w,top),**{f'drop_{q}':exclude(w,j) for j,q in enumerate(QS)}}
        val={k:v@p for k,v in choices.items()}
        ident=dict(zip(KEYS,sk));info=dict(**ident,cohort=cohort,paper_label=CL[truth],paper_score=actual.score,
            original_pred=CL[orig],heaviest_question=QS[top],heaviest_weight=w[top])
        for k,pr in val.items():
            est=int(pr.argmax());status=('rescued' if est==truth else 'harmed') if (est==truth)!=(orig==truth) else ('still_correct' if est==truth else 'still_wrong')
            variants.append(dict(**info,aggregation=k,pred=CL[est],correct=int(est==truth),transition=status,
                changed=int(est!=orig),q6_weight=float(choices[k][-1]),**dict(zip(COLS,pr))))
        for j,q in enumerate(QS):
            lab=labels.loc[(sk[-1],q)];pr=val[f'drop_{q}'];pred=int(p[j].argmax());new=int(pr.argmax())
            deletion=('rescued' if new==truth else 'harmed') if (new==truth)!=(orig==truth) else ('still_correct' if new==truth else 'still_wrong')
            status=orig==2 and truth!=2 and pred==2 and lab.answer_label=='低'
            # For the overprediction mechanism, compare P(high)-P(written truth);
            # q's contribution to the pooled margin is exactly weight * its margin.
            risk_margin=p[j,2]-p[j,truth]
            answer.append(dict(**info,question_id=q,answer_argmax=CL[pred],answer_weight=w[j],is_heaviest=bool(j==top),
                more_than_equal_weight=bool(w[j]>1/6+1e-12),oral_grade=lab.answer_label,rating_source=lab.rating_source,
                paper_high_overprediction=(orig==2 and truth!=2),low_oral_high_and_subject_overprediction=status,
                answer_high_vs_truth_margin=risk_margin,weighted_high_vs_truth_contribution=w[j]*risk_margin,
                high_vs_truth_margin_before=start[2]-start[truth],high_vs_truth_margin_after=pr[2]-pr[truth],
                drop_transition=deletion,drop_pred=CL[new],uniform_pred=CL[val['uniform'].argmax()],
                duration_seconds=lab.duration_s,internal_speech_ratio=lab.raw_internal_speech_ratio,
                activity_onset_s=lab.raw_first_activity_s,continuous_speech_mean_s=lab.raw_continuous_speech_s,
                **dict(zip(COLS,p[j]))))
    assert seen==len(b)==108 and max_diff<1e-12
    cases=pd.DataFrame(answer);vv=pd.DataFrame(variants)
    for sg,g in vv.groupby(['scope','model','aggregation'],sort=False):
        y=g.paper_label.to_list();yhat=g.pred.to_list();status=g.transition.value_counts()
        cm=confusion_matrix(y,yhat,labels=CL)
        scores.append(dict(scope=sg[0],model=sg[1],aggregation=sg[2],n=len(g),n_correct=int(g.correct.sum()),
            accuracy=g.correct.mean(),n_high_pred=int(g.pred.eq('高').sum()),macro_f1=f1_score(y,yhat,labels=CL,average='macro',zero_division=0),
            middle_correct=int(cm[1,1]),middle_n=int(cm[1].sum()),changed=int(g.changed.sum()),
            rescued=int(status.get('rescued',0)),harmed=int(status.get('harmed',0)),cm=cm.tolist()))
    over=[]
    for (scope,model),g in cases.groupby(['scope','model']):
        flag=g[g.low_oral_high_and_subject_overprediction];heavy=flag[flag.is_heaviest]
        over.append(dict(scope=scope,model=model,n_people=g.participant_id.nunique(),
             overpredicted_high_people=g.loc[g.paper_high_overprediction,'participant_id'].nunique(),
             n_people_with_same_pattern=flag.participant_id.nunique(),n_answer_cases=len(flag),
             n_people_with_heaviest_pattern=heavy.participant_id.nunique(),heaviest_answer_cases=len(heavy),
             people_heaviest=';'.join(heavy.participant_id),n_people_rescued_by_dropping_a_single_matched_answer=flag.loc[flag.drop_transition=='rescued','participant_id'].nunique()))
    similar=cases[cases.low_oral_high_and_subject_overprediction].sort_values(
        ['scope','model','participant_id','weighted_high_vs_truth_contribution'],ascending=[True,True,True,False])
    csv(out,'aggregate_comparison.csv',scores)
    csv(out,'participant_comparison.csv',vv)
    csv(out,'similar_overprediction_summary.csv',over)
    csv(out,'similar_answer_cases.csv',similar)
    csv(out,'answer_contributions_and_single_removals.csv',cases)
    csv(out,'P002_6回答の確認結果.csv',labels.loc['P002'].reset_index().assign(participant_id='P002',q6_user_note=lambda x:np.where(x.question_id=='q6','聴取では息・フィラー・物音なし','')))
    starter=vv[(vv.participant_id=='P002') & (vv.model=='fusion')]
    csv(out,'P002_集約方法別の判定.csv',starter)
    (out/'validation.json').write_text(json.dumps(dict(reproduced_people_by_scope_model=seen,reproduction_largest_abs_probability_error=max_diff,
        fixed_predictions=True,refitted_models=0,rating_sources={'P002':'user listening, six answers','all_other_people':'archived provisional AI; not human confirmed'},
        similar_case_rule='paper label not high, original pooled label high, answer rated low and its model argmax high; heavy means highest pooling weight among six'),ensure_ascii=False,indent=2))
    print(f'Validated {seen} subject-model-scope predictions: {out}')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE/'answer_weight_impact');out=ap.parse_args().out.resolve()
    if out==HERE or not out.is_relative_to(HERE):ap.error('Output must be a new subdirectory of diagnosis/')
    run(out)
