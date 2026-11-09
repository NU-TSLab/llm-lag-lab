"""All190 old20-minus-two training sets, same added8; never select best test result."""
from study import *

def main():
    d=FollowData();e=Engine(d);rows=[];choices=[];start=time.monotonic()
    for iteration,excluded in enumerate(itertools.combinations(d.old,2),1):
        train=tuple(p for p in d.old if p not in excluded)
        for family in ['text','fusion','fusion_activity']:
            winner,scores=e.select(train,family,activity=True);T=e.T(train,family);choices.append(dict(iteration=iteration,family=family,excluded=';'.join(d.ids[p] for p in excluded),rule=winner['rule'],calibrated=winner['calibrated'],T=T,inner_f1=winner['macro_f1']))
            for method in ['confidence','uniform','selected']:
                prediction=[];prob=[]
                rule=winner['rule'] if method=='selected' else method;cal=winner['calibrated'] if method=='selected' else False
                for person in d.new:
                    ix=d.person_rows[person];p=e.raw(train,family)[ix];pr=aggregate(temperature_apply(p,T) if cal else p,rule,d.S[ix]);prob.append(pr);prediction.append(int(pr.argmax()))
                y=e.py[d.new];rows.append(dict(iteration=iteration,family=family,method=method,excluded=';'.join(d.ids[p] for p in excluded),**metric(y,prediction),**probabilistic_metrics(y,prob)))
        if iteration%25==0:print('old20 minus two',iteration,'fits',e.fits,'elapsed',round(time.monotonic()-start,1),flush=True)
    f=pd.DataFrame(rows);csv_new('external_subsets/metrics.csv',f);csv_new('external_subsets/choices.csv',choices);summary=[]
    for (family,method),z in f.groupby(['family','method']):
        base=f[(f.family=='text')&(f.method=='selected')].set_index('iteration');delta=z.set_index('iteration').accuracy-base.accuracy
        summary.append(dict(family=family,method=method,n_subsets=len(z),accuracy_mean=float(z.accuracy.mean()),accuracy_min=float(z.accuracy.min()),accuracy_max=float(z.accuracy.max()),f1_mean=float(z.macro_f1.mean()),n_better=int((delta>0).sum()),n_equal=int((delta==0).sum()),n_worse=int((delta<0).sum())))
    csv_new('external_subsets/summary.csv',summary);json_new('external_subsets/validation.json',dict(n_subsets=190,training_people=18,test_people=8,base_fits=e.fits,temperature_fits=e.temperature_fits,seconds=time.monotonic()-start,
      interpretation='Training sensitivity of the same inspected added8. Subsets overlap and are not independent trials. Do not choose exclusions by test accuracy.'))
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main()
