from study import *

def main():
    d=FollowData();e=Engine(d);families=['text','audio','fusion','fusion_activity'];rows=[];choice=[];inner=[];temperatures=[];start=time.monotonic()
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for fold,(train,test) in enumerate(d.splits(scope)):
            for family in families:
                winner,candidates=e.select(train,family,activity=True)
                for r in candidates:inner.append(dict(scope=scope,fold=fold,family=family,**r))
                T=e.T(train,family);Tp=e.person_T(train,family)
                choice.append(dict(scope=scope,fold=fold,family=family,rule=winner['rule'],calibrated=winner['calibrated'],T=T,train_people=';'.join(d.ids[p] for p in train),test_people=';'.join(d.ids[p] for p in test)))
                menu=e.menu(family,activity=True)+[('selected',True),('post_person_temperature',True)]
                for person in test:
                    ix=d.person_rows[person];raw=e.raw(train,family)[ix]
                    for rule,cal in menu:
                        if rule=='selected':rr=winner['rule'];cc=winner['calibrated']
                        else:rr=rule;cc=cal
                        if rule=='post_person_temperature':
                            p=temperature_apply(aggregate(raw),Tp);assert p.argmax()==aggregate(raw).argmax();maxweight=weights(raw,'confidence').max()
                        else:
                            pp=temperature_apply(raw,T) if cc else raw;p=aggregate(pp,rr,d.S[ix]);maxweight=(np.nan if rr=='median' else weights(pp,rr,d.S[ix]).max())
                        rows.append(dict(scope=scope,family=family,method=rule,calibrated=cal,participant_id=d.ids[person],cohort=d.cohort[person],truth=LABELS[e.py[person]],predicted=LABELS[p.argmax()],p_low=p[0],p_mid=p[1],p_high=p[2],maximum_answer_weight=float(maxweight),temperature=T if rule!='post_person_temperature' else Tp,selected_rule=rr,selected_calibration=cc))
                temperatures.append(dict(scope=scope,fold=fold,family=family,answer_T=T,person_T=Tp))
            if (fold+1)%7==0:print('aggregation',scope,fold+1,'base fits',e.fits,'elapsed',round(time.monotonic()-start,1),flush=True)
    f=pd.DataFrame(rows);metrics=[]
    for key,z in f.groupby(['scope','family','method','calibrated']):
        y=np.array([LABELS.index(x) for x in z.truth]);p=z[['p_low','p_mid','p_high']].to_numpy();metrics.append(dict(zip(['scope','family','method','calibrated'],key),**metric(y,p.argmax(1)),**probabilistic_metrics(y,p)))
    csv_new('aggregation/predictions.csv',f);csv_new('aggregation/metrics.csv',metrics);csv_new('aggregation/choices.csv',choice);csv_new('aggregation/inner_scores.csv',inner);csv_new('aggregation/temperatures.csv',temperatures)
    # Validate that original fixed class predictions remain exactly reproduced.
    for scope,expected in [('old20_LOPO',{'text':9,'audio':17,'fusion':17}),('all28_LOPO',{'text':14,'audio':22,'fusion':23}),('old20_to_new8',{'text':6,'audio':3,'fusion':4})]:
        for family,count in expected.items():assert next(r['correct'] for r in metrics if r['scope']==scope and r['family']==family and r['method']=='confidence' and r['calibrated']==False)==count
    json_new('aggregation/validation.json',dict(original_counts_reproduced=True,base_fits=e.fits,temperature_fits=e.temperature_fits,seconds=time.monotonic()-start,
      calibration='Answer temperature from training-only OOF; during inner aggregation choice calibrator is fitted inside inner-training participants via another OOF layer. Bounds .25..4.',
      limits='Previously explored28; fixed original features/VAD; no independent final evaluation.'))
    print(pd.DataFrame(metrics).query("scope=='old20_to_new8' and (method=='selected' or method=='uniform' or method=='cap025')")[['family','method','calibrated','correct','n','nll','brier']].to_string(index=False))
if __name__=='__main__':main()
