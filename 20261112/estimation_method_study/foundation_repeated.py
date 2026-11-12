from foundation_engine import *
from sklearn.model_selection import StratifiedKFold
from datetime import datetime,timezone
import argparse


def main():
    p=argparse.ArgumentParser();p.add_argument('--until-utc',required=True);p.add_argument('--max-repeats',type=int,default=30)
    args=p.parse_args();end=datetime.fromisoformat(args.until_utc).timestamp();metrics=[];start=time.monotonic()
    for repeat in range(1,args.max_repeats+1):
        if datetime.now(timezone.utc).timestamp()>end-120:break
        e=FoundationEngine();rows=[]
        for scope,pop in [('all28',np.arange(28)),('old20',e.d.old)]:
            cv=StratifiedKFold(n_splits=4,shuffle=True,random_state=2026111200+repeat)
            for fold,(ii,jj) in enumerate(cv.split(pop,e.y[pop])):
                train,test=tuple(pop[ii]),tuple(pop[jj]);assert not set(train)&set(test)
                for family in ['text','audio','fusion']:
                    for method in FOUNDATION_METHODS:
                        out=e.raw(train,family,method,tuple(pop))
                        for person in test:rows.append(dict(scope=scope,fold=fold,family=family,method=method,
                            participant_id=e.d.ids[person],truth=int(e.y[person]),predicted=int(out[person].argmax())))
            frame=pd.DataFrame([r for r in rows if r['scope']==scope])
            for (family,method),z in frame.groupby(['family','method']):
                metrics.append(dict(scope=scope,repeat=repeat,family=family,method=method,**metric(z.truth,z.predicted)))
        json_new(f'foundation_repeated/replicates/repeat_{repeat:04d}.json',dict(repeat=repeat,predictions=rows,
            seconds=time.monotonic()-start,foundation_fits=e.fits,network_attempts=e.network_attempts))
        print('foundation repeated',repeat,'seconds',round(time.monotonic()-start,1),flush=True)
    f=pd.DataFrame(metrics);assert len(f)>0
    summary=[]
    for key,z in f.groupby(['scope','family','method']):summary.append(dict(zip(['scope','family','method'],key),
        repeats=z.repeat.nunique(),accuracy_mean=float(z.accuracy.mean()),accuracy_sd=float(z.accuracy.std()),
        macro_f1_mean=float(z.macro_f1.mean()),mid_recall_mean=float(z.recall_mid.mean())))
    csv_new('foundation_repeated/metrics.csv',metrics);csv_new('foundation_repeated/summary.csv',summary)
    json_new('foundation_repeated/validation.json',dict(repeats=int(f.repeat.max()),seconds=time.monotonic()-start,
        until_utc=args.until_utc,fixed_seed_and_models=True,
        caveat='Same participants reused. Fixed model comparison, not independent cohort evaluation. Same split seeds as main repeated study.'))
    print('Foundation repeated complete',int(f.repeat.max()),flush=True)


if __name__=='__main__':main()
