"""Descriptive split stability and exact within-model diagnostic attributions."""
from run import *
import math
from scipy.special import softmax
from scipy.stats import spearmanr


def cm_metrics(cm):
    cm=np.asarray(cm);support=cm.sum(-1);predicted=cm.sum(-2);diag=np.diagonal(cm,axis1=-2,axis2=-1)
    recall=np.divide(diag,support,out=np.zeros_like(diag,dtype=float),where=support>0)
    precision=np.divide(diag,predicted,out=np.zeros_like(diag,dtype=float),where=predicted>0)
    f1=np.divide(2*recall*precision,recall+precision,out=np.zeros_like(recall),where=recall+precision>0)
    return dict(correct=diag.sum(-1),accuracy=diag.sum(-1)/cm.sum((-2,-1)),macro_f1=f1.mean(-1),recall=recall)


def main():
    z=np.load(HERE/'predictions_and_models.npz');test=z['test_people'];train=z['train_people'];prob=z['probabilities'];pred=prob.argmax(-1)
    y=z['truth'][test];correct=pred==y[:,None,:];N=len(test);people=pd.read_csv(HERE/'people.csv');splits=pd.read_csv(HERE/'splits.csv')
    ids=list(z['person_ids']);testflat=test.ravel();truthflat=y.ravel();families=list(z['families']);summaries=[];trialrows=[];by_person=[];pooled=[];pairrows=[];cond=[]
    cms={};split_accuracy={}
    for f,family in enumerate(families):
        cm=np.zeros((N,3,3),int)
        for a0 in range(3):
            for b0 in range(3):cm[:,a0,b0]=((y==a0)&(pred[:,f]==b0)).sum(1)
        cms[family]=cm;mm=cm_metrics(cm);split_accuracy[family]=mm['accuracy'];total=cm.sum(0);tt=cm_metrics(total)
        summaries.append(dict(family=family,trials=N,mean_accuracy=float(mm['accuracy'].mean()),median_accuracy=float(np.median(mm['accuracy'])),
            min_accuracy=float(mm['accuracy'].min()),max_accuracy=float(mm['accuracy'].max()),p025_accuracy=float(np.quantile(mm['accuracy'],.025)),
            p975_accuracy=float(np.quantile(mm['accuracy'],.975)),mean_macro_f1=float(mm['macro_f1'].mean()),
            perfect_trials=int((mm['correct']==6).sum()),zero_trials=int((mm['correct']==0).sum()),
            pooled_macro_f1=float(tt['macro_f1']),pooled_cm=json.dumps(total.tolist()),initial_trial_correct=int(mm['correct'][0])))
        flatpred=pred[:,f].ravel();flatprob=prob[:,f].reshape(-1,3);flatcorrect=correct[:,f].ravel()
        for b in range(N):trialrows.append(dict(trial=b+1,family=family,correct=int(mm['correct'][b]),accuracy=mm['accuracy'][b],macro_f1=mm['macro_f1'][b]))
        for i,r in people.iterrows():
            use=testflat==i;pp=flatprob[use];pr=flatpred[use];cor=flatcorrect[use];margin=np.sort(pp,axis=1)[:,-1]-np.sort(pp,axis=1)[:,-2]
            ent=-(pp*np.log(np.maximum(pp,1e-12))).sum(1)
            by_person.append(dict(family=family,participant_id=r.participant_id,cohort=r.cohort,official_score=r.score,truth=r.truth,
                evaluations=int(use.sum()),correct=int(cor.sum()),error_rate=float((~cor).mean()),
                predicted_low_rate=float((pr==0).mean()),predicted_mid_rate=float((pr==1).mean()),predicted_high_rate=float((pr==2).mean()),
                p_low_mean=float(pp[:,0].mean()),p_mid_mean=float(pp[:,1].mean()),p_high_mean=float(pp[:,2].mean()),
                p_true_std=float(pp[:,LABELS.index(r.truth)].std()),mean_margin=float(margin.mean()),
                mean_margin_correct=float(margin[cor].mean()) if cor.any() else np.nan,
                mean_margin_wrong=float(margin[~cor].mean()) if (~cor).any() else np.nan,
                prediction_entropy=float(ent.mean()),boundary_distance=float(min(abs(r.score-36),abs(r.score-56)))))
        for cohort in ['old20','new8']:
            use=people.cohort.to_numpy()[testflat]==cohort
            for target in range(3):
                ii=use&(truthflat==target)
                if ii.any():pooled.append(dict(family=family,cohort=cohort,truth=LABELS[target],unique_people=int(((people.cohort==cohort)&(people.truth==LABELS[target])).sum()),
                    repeated_evaluations=int(ii.sum()),correct=int(flatcorrect[ii].sum()),recall=float(flatcorrect[ii].mean())))
        for cov in ['test_mid','test_high','test_new']:
            for value in sorted(splits[cov].unique()):
                use=splits[cov].to_numpy()==value
                cond.append(dict(family=family,composition_variable=cov,value=int(value),splits=int(use.sum()),
                    mean_accuracy=float(mm['accuracy'][use].mean()),perfect_rate=float((mm['correct'][use]==6).mean())))
    for f,family in enumerate(families[1:],1):
        ca=correct[:,0];cb=correct[:,f];gain=~ca&cb;harm=ca&~cb
        for i,r in people.iterrows():
            use=test==i
            pairrows.append(dict(comparison=family+'_vs_text',participant_id=r.participant_id,truth=r.truth,evaluations=int(use.sum()),
                rescued=int(gain[use].sum()),harmed=int(harm[use].sum()),both_correct=int((ca&cb)[use].sum()),both_wrong=int((~ca&~cb)[use].sum()),
                rescue_rate=float(gain[use].mean()),harm_rate=float(harm[use].mean())))
    csv_new('summary.csv',summaries);csv_new('trial_metrics.csv',trialrows);csv_new('participant_stability.csv',by_person)
    csv_new('class_cohort_results.csv',pooled);csv_new('rescue_harm_by_person.csv',pairrows);csv_new('composition_sensitivity.csv',cond)
    person=pd.DataFrame(by_person);association=[]
    for family in families:
        ss=person[person.family==family];rr=spearmanr(ss.boundary_distance,ss.error_rate)
        association.append(dict(family=family,people=28,boundary_distance_vs_error_rho=float(rr.statistic),p_descriptive=float(rr.pvalue),
            warning='28 persons only; repeated model evaluations not independent new participants; exploratory prior selection remains'))
    csv_new('boundary_diagnostics.csv',association)
    # How do decisions depend on which peers enter training? Descriptive random-split sensitivity.
    peers=[];is_train=np.zeros((N,28),bool);is_train[np.arange(N)[:,None],train]=True
    for i in range(28):
        rows,positions=np.where(test==i);err=~correct[rows,2,positions]
        for peer in range(28):
            if peer==i:continue
            inc=is_train[rows,peer]
            peers.append(dict(target=ids[i],training_peer=ids[peer],included_n=int(inc.sum()),excluded_n=int((~inc).sum()),
                included_error_rate=float(err[inc].mean()),excluded_error_rate=float(err[~inc].mean()),
                difference_included_minus_excluded=float(err[inc].mean()-err[~inc].mean())))
    csv_new('training_peer_sensitivity.csv',peers)
    # Selected case review is diagnostic only. It is not a new model or held-out performance estimate.
    d=Data();fperson=person[person.family=='fusion'].sort_values(['error_rate','participant_id'],ascending=[False,True])
    targets=list(fperson.participant_id.head(4))
    rescues=pd.DataFrame(pairrows).query("comparison=='fusion_vs_text'").sort_values(['rescue_rate','participant_id'],ascending=[False,True])
    targets+=list(rescues[~rescues.participant_id.isin(targets)].participant_id.head(2))
    cases=[];parts=[];answer_cases=[]
    for pid in targets:
        i=ids.index(pid);runs,positions=np.where(test==i);truth=int(z['truth'][i]);bad=pred[runs,2,positions]!=truth
        # A frequent-error person: first most-common wrong direction. A rescue person: first rescue.
        if pid in list(fperson.participant_id.head(4)) and bad.any():
            wrong_counts=np.bincount(pred[runs[bad],2,positions[bad]],minlength=3);wrong=int(wrong_counts.argmax())
            use=np.flatnonzero(bad&(pred[runs,2,positions]==wrong))[0]
        else:
            use=np.flatnonzero((pred[runs,0,positions]!=truth)&(pred[runs,2,positions]==truth))[0]
            wrong=int(pred[runs[use],0,positions[use]])
        b=int(runs[use]);pos=int(positions[use]);X=d.matrix(tuple(train[b]),'fusion')[d.person_rows[i]]
        B=z['coefficients_scaled'][b,2];inter=z['intercepts_scaled'][b,2]
        values={};qs={}
        for mask in range(8):
            xx=X.copy()
            for k in range(3):
                if not mask&(1<<k):xx[:,k+2]=0
            raw=softmax(xx@B.T+inter,axis=1);rr=pool(raw,[0,1,2]);qq=rr['three']
            values[mask]=float(qq[truth]-qq[wrong]);qs[mask]=qq
        assert np.allclose(qs[7],prob[b,2,pos],atol=1e-10)
        contribution=[]
        for k in range(3):
            val=0.
            for mask in range(8):
                if mask&(1<<k):continue
                size=mask.bit_count();weight=math.factorial(size)*math.factorial(2-size)/math.factorial(3)
                val+=weight*(values[mask|(1<<k)]-values[mask])
            contribution.append(val)
            parts.append(dict(participant_id=pid,trial=b+1,feature=['発声待ち時間','平均連続発話時間','内部発話割合'][k],
                contribution_to_true_minus_competing_probability=val,mean_scaled_input=float(X[:,k+2].mean()),
                reference='0 after train-only median/IQR scaling; not a causal acoustic intervention'))
        assert np.isclose(sum(contribution),values[7]-values[0])
        ordered=np.sort(prob[b,2,pos]);case=dict(participant_id=pid,trial=b+1,truth=LABELS[truth],competing_label=LABELS[wrong],
            text_prediction=LABELS[pred[b,0,pos]],fusion_prediction=LABELS[pred[b,2,pos]],neutral_audio_prediction=LABELS[qs[0].argmax()],
            p_true=float(qs[7][truth]),p_competing=float(qs[7][wrong]),full_true_minus_competing=values[7],neutral_true_minus_competing=values[0],
            own_audio_change=values[7]-values[0],max_answer_weight=float(z['answer_weights'][b,2,pos].max()))
        cases.append(case)
        for qn in range(6):
            pp=z['answer_probabilities'][b,2,pos,qn]
            answer_cases.append(dict(participant_id=pid,trial=b+1,question_id=qn+1,weight=z['answer_weights'][b,2,pos,qn],
                predicted=LABELS[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2]))
        d.matrices.clear()
    csv_new('diagnostic_cases.csv',cases);csv_new('diagnostic_audio_shapley.csv',parts);csv_new('diagnostic_answer_probabilities.csv',answer_cases)
    # Direction of coefficients is mathematical model behavior, not the sign of a causal knowledge effect.
    signs=[]
    for low,high in [(0,1),(1,2),(0,2)]:
        differences=z['coefficients_scaled'][:,2,high]-z['coefficients_scaled'][:,2,low]
        for j,feature in enumerate(['文章難易度','専門語彙難易度','発声待ち時間','平均連続発話時間','内部発話割合']):
            signs.append(dict(contrast=LABELS[high]+'対'+LABELS[low],feature=feature,positive_fraction=float((differences[:,j]>0).mean()),
                median_standardized_coefficient_difference=float(np.median(differences[:,j]))))
    csv_new('coefficient_directions.csv',signs)
    # Descriptive original transcripts, only for checking interpretations, never used to train models.
    labels=pd.read_csv(ROOT/'20261109/answer_label_independent_trial/outputs/run_ucqyxsb4/新規_回答内容ラベル168.csv')
    reviews=[]
    for pid in targets:
        bb=labels[labels.participant_id==pid]
        for r in bb.itertuples():reviews.append(dict(participant_id=pid,question_id=r.question_id,provisional_content_label=r.answer_label,
            human_review_required=r.review_required,transcript=r.transcript_original))
    csv_new('case_transcripts_for_review.csv',reviews)
    json_new('analysis_validation.json',dict(trials=N,n_prediction_events=N*6*3,n_unique_people=28,
        first_trial_correct=dict(zip(families,[int(correct[0,i].sum()) for i in range(3)])),
        note='Counts across repeated splits are dependent descriptive events, not independent test subjects. No new inferential p values on these counts.',
        shapley_sum_and_saved_probability_match=True))
    print(pd.DataFrame(summaries).to_string(index=False))
    print(fperson[['participant_id','truth','error_rate','predicted_low_rate','predicted_mid_rate','predicted_high_rate']].head(12).to_string(index=False))
    print(pd.DataFrame(cases).to_string(index=False))


if __name__=='__main__':main()
