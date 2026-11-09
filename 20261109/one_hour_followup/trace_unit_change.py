"""Controlled five-stage decomposition and raw-coordinate coefficient check for P025."""
from study import *

def main():
    agg=pd.read_csv(OUT/'aggregation/predictions.csv');pool=pd.read_csv(OUT/'pooling/predictions.csv');scaler=pd.read_csv(OUT/'scaler/predictions.csv');unit=pd.read_csv(OUT/'unit/predictions.csv')
    definitions=[('A_confidence_probability',agg[(agg.family=='fusion')&(agg.method=='confidence')&~agg.calibrated]),
      ('B_uniform_probability',pool[(pool.family=='fusion')&(pool.method=='uniform_probabilities')]),
      ('C_uniform_linear_score',pool[(pool.family=='fusion')&(pool.method=='mean_logits')]),
      ('D_train_person_mean_answer_scale',scaler[(scaler.family=='fusion')&(scaler.stage=='fixed')]),
      ('E_train_person_mean_person_scale',unit[(unit.family=='fusion')&(unit.representation=='person_mean')&(unit.stage=='fixed')])]
    metrics=[];people=[]
    for name,frame in definitions:
        for scope,z in frame.groupby('scope'):
            y=np.array([LABELS.index(v) for v in z.truth]);p=z[['p_low','p_mid','p_high']].to_numpy();metrics.append(dict(scope=scope,stage=name,**metric(y,p.argmax(1)),**probabilistic_metrics(y,p)))
        for r in frame.itertuples():people.append(dict(scope=r.scope,stage=name,participant_id=r.participant_id,truth=r.truth,predicted=r.predicted))
    csv_new('trace/stage_metrics.csv',metrics);csv_new('trace/stage_people.csv',people)
    d=FollowData();e=Engine(d);train=tuple(d.old);tr=d.rows(train);raw=d.inputs(train,'fusion');assert np.isfinite(raw).all();person_raw=np.array([raw[d.person_rows[p]].mean(0) for p in range(28)])
    answer_scaler=RobustScaler().fit(raw[tr]);person_scaler=RobustScaler().fit(person_raw[list(train)]);models={};scales=[];rows=[]
    combinations=[('answer_center_answer_scale',answer_scaler.center_,answer_scaler.scale_),('person_center_answer_scale',person_scaler.center_,answer_scaler.scale_),('answer_center_person_scale',answer_scaler.center_,person_scaler.scale_),('person_center_person_scale',person_scaler.center_,person_scaler.scale_)]
    for name,center,scale in combinations:
        x=(person_raw-center)/scale;clf=classifier().fit(x[list(train)],e.py[list(train)],sample_weight=np.repeat(6.,len(train)));p=clf.predict_proba(x);models[name]=p
        rawcoef=clf.coef_/scale;rawintercept=clf.intercept_-rawcoef@center;assert np.allclose(person_raw@rawcoef.T+rawintercept,clf.decision_function(x),atol=1e-9)
        person=d.people['P025'];contrast=rawcoef[1]-rawcoef[0];intercept=float(rawintercept[1]-rawintercept[0]);terms=contrast*person_raw[person]
        for j,feature in enumerate(['sentence','vocabulary','relative_onset','relative_run','relative_ratio']):
            scales.append(dict(model=name,feature=feature,center=float(center[j]),scale=float(scale[j])))
            rows.append(dict(model=name,participant_id='P025',contrast='中−低',feature=feature,person_mean_value=float(person_raw[person,j]),raw_weight_difference=float(contrast[j]),logit_contribution=float(terms[j])))
        rows.append(dict(model=name,participant_id='P025',contrast='中−低',feature='intercept',person_mean_value=1.,raw_weight_difference=intercept,logit_contribution=intercept))
        assert np.isclose(terms.sum()+intercept,clf.decision_function(x)[person,1]-clf.decision_function(x)[person,0],atol=1e-8)
    # Center-only changes must not alter the actual class decisions here.
    assert np.array_equal(models['answer_center_answer_scale'].argmax(1),models['person_center_answer_scale'].argmax(1))
    assert np.array_equal(models['answer_center_person_scale'].argmax(1),models['person_center_person_scale'].argmax(1))
    csv_new('trace/centers_scales.csv',scales);csv_new('trace/P025_raw_coordinate_contributions.csv',rows)
    csv_new('trace/center_scale_predictions.csv',[dict(model=name,participant_id=d.ids[who],truth=LABELS[e.py[who]],predicted=LABELS[p[who].argmax()],p_low=p[who,0],p_mid=p[who,1],p_high=p[who,2]) for name,p in models.items() for who in d.new])
    json_new('trace/validation.json',dict(same_original_five_features=True,no_feature_added=True,all_comparisons_C_0p1_balanced=True,person_training_weight=6,raw_coordinate_logits_verified=True,center_only_class_invariance=True,
      caution='Computation mechanism of the fitted classifier, not a causal explanation of actual knowledge. All8 already inspected.'))
    print(pd.DataFrame(metrics).query("scope=='old20_to_new8'")[['stage','correct','n']].to_string(index=False))
if __name__=='__main__':main()
