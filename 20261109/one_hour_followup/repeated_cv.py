"""Time-bounded repeated participant splits of the new aggregation/calibration procedure."""
from study import *
from sklearn.model_selection import StratifiedKFold
from datetime import datetime,timezone
import argparse

def main():
    p=argparse.ArgumentParser();p.add_argument('--until-utc',required=True);p.add_argument('--max-repeats',type=int,default=399);args=p.parse_args();end=datetime.fromisoformat(args.until_utc).timestamp()
    results=[];start=time.monotonic()
    for repeat in range(1,args.max_repeats+1):
        if datetime.now(timezone.utc).timestamp()>=end-90:break
        d=FollowData();e=Engine(d);metrics=[];predictions=[];choice=[]
        for scope,pool in [('all28',np.arange(28)),('old20',d.old)]:
            split=StratifiedKFold(n_splits=4,shuffle=True,random_state=2026110900+repeat)
            for fold,(ii,jj) in enumerate(split.split(pool,e.py[pool])):
                train=tuple(pool[ii]);test=tuple(pool[jj]);assert not set(train)&set(test)
                winners={}
                for family in ['text','fusion']:
                    winner,scored=e.select(train,family,activity=False);winners[family]=winner
                    choice.append(dict(scope=scope,fold=fold,family=family,rule=winner['rule'],calibrated=winner['calibrated'],inner_f1=winner['macro_f1']))
                    T=e.T(train,family)
                    for person in test:
                        ix=d.person_rows[person];raw=e.raw(train,family)[ix]
                        for method,rule,cal in [('confidence','confidence',False),('uniform','uniform',False),('calibrated_confidence','confidence',True),('selected',winner['rule'],winner['calibrated'])]:
                            prob=aggregate(temperature_apply(raw,T) if cal else raw,rule)
                            predictions.append(dict(scope=scope,family=family,method=method,participant_id=d.ids[person],truth=int(e.py[person]),predicted=int(prob.argmax()),p=prob.tolist()))
                pick=max(['text','fusion'],key=lambda f:(winners[f]['macro_f1'],winners[f]['balanced_accuracy'],winners[f]['accuracy'],f=='text'))
                for person in test:
                    rr=next(r for r in predictions if r['scope']==scope and r['family']==pick and r['method']=='selected' and r['participant_id']==d.ids[person]);copy=dict(rr);copy.update(family='choose_text_or_fusion',method='selected');predictions.append(copy)
            frame=pd.DataFrame([r for r in predictions if r['scope']==scope])
            for (family,method),z in frame.groupby(['family','method']):
                yy=z.truth.to_numpy();pp=np.array(z.p.tolist());metrics.append(dict(repeat=repeat,scope=scope,family=family,method=method,**metric(yy,pp.argmax(1)),**probabilistic_metrics(yy,pp)))
        row=dict(repeat=repeat,metrics=metrics,choices=choice,predictions=predictions,base_fits=e.fits,temperature_fits=e.temperature_fits,elapsed=time.monotonic()-start)
        json_new(f'repeated/replicates/repeat_{repeat:04d}.json',row);results+=metrics
        print('repeated calibrated aggregation',repeat,'elapsed',round(time.monotonic()-start,1),flush=True)
    assert len(results)>0
    frame=pd.DataFrame(results);csv_new('repeated/metrics.csv',frame);summary=[]
    for (scope,family,method),z in frame.groupby(['scope','family','method']):
        base=frame[(frame.scope==scope)&(frame.family=='text')&(frame.method=='selected')].set_index('repeat');delta=z.set_index('repeat').accuracy-base.accuracy
        summary.append(dict(scope=scope,family=family,method=method,n_repeats=len(z),accuracy_mean=float(z.accuracy.mean()),accuracy_sd=float(z.accuracy.std()),f1_mean=float(z.macro_f1.mean()),nll_mean=float(z.nll.mean()),brier_mean=float(z.brier.mean()),
          n_better_than_text_selected=int((delta>0).sum()),n_equal=int((delta==0).sum()),n_worse=int((delta<0).sum())))
    csv_new('repeated/summary.csv',summary);json_new('repeated/validation.json',dict(completed_repeats=int(frame.repeat.max()),until_utc=args.until_utc,elapsed_seconds=time.monotonic()-start,
      note='Fourfold stratification is by participant class. Same people reused; split distributions are not independent-sample CIs or future success probabilities. Full training-only calibration and aggregation selection repeated. Fixed LR C=.1 balanced.'))
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main()
