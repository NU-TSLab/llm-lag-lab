"""Time-bounded full nested model comparisons on repeated participant splits."""
from research import *
from methods import MethodStudy, CONFIG
from sklearn.model_selection import StratifiedKFold
from datetime import datetime, timezone
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--until-utc', required=True)
    p.add_argument('--max-repeats', type=int, default=999)
    args = p.parse_args()
    end = datetime.fromisoformat(args.until_utc).timestamp()
    results = []
    started = time.monotonic()
    for repeat in range(1, args.max_repeats + 1):
        if datetime.now(timezone.utc).timestamp() > end - 120:
            break
        s = MethodStudy()
        rows, chosen = [], []
        for scope, pool in [('all28', np.arange(28)), ('old20', s.d.old)]:
            cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=2026111200 + repeat)
            for fold, (ii, jj) in enumerate(cv.split(pool, s.y[pool])):
                train, test = tuple(pool[ii]), tuple(pool[jj])
                available = []
                for family in ['text','audio','fusion']:
                    raw = s.e.raw(train, family)
                    inner_pp = []
                    for person in train:
                        inner = tuple(i for i in train if i != person)
                        inner_pp.append(aggregate(s.e.raw(inner, family)[s.d.person_rows[person]]))
                    mm = metric(s.y[list(train)], np.array(inner_pp).argmax(1))
                    available.append(dict(family=family,method='legacy_answer_lr',config=0,**mm))
                    for person in test:
                        pp=aggregate(raw[s.d.person_rows[person]])
                        rows.append(dict(scope=scope, family=family, method='legacy_answer_lr',
                            participant_id=s.d.ids[person], truth=int(s.y[person]), predicted=int(pp.argmax())))
                    for method in CONFIG:
                        winner, _ = s.choose(train, family, method)
                        out = s.predict(train, family, method, winner['config'])
                        available.append(dict(family=family,method=method,**winner))
                        chosen.append(dict(scope=scope,fold=fold,family=family,method=method,config=winner['config']))
                        for person in test:
                            rows.append(dict(scope=scope,family=family,method=method,participant_id=s.d.ids[person],
                                truth=int(s.y[person]),predicted=int(out['p'][person].argmax())))
                order=['legacy_answer_lr']+list(CONFIG)
                for selection, poolc in [('select_fusion', [r for r in available if r['family']=='fusion']),
                                         ('select_all', available)]:
                    best=max(poolc,key=lambda r:(r['macro_f1'],r['balanced_accuracy'],r['accuracy'],
                        -order.index(r['method']),r['family']=='text',r['family']=='audio'))
                    for person in test:
                        rr=next(r for r in rows if r['scope']==scope and r['family']==best['family'] and
                            r['method']==best['method'] and r['participant_id']==s.d.ids[person])
                        rows.append(dict(rr,family=selection,method='selected'))
            frame=pd.DataFrame([r for r in rows if r['scope']==scope])
            for (family,method),z in frame.groupby(['family','method']):
                results.append(dict(repeat=repeat,scope=scope,family=family,method=method,**metric(z.truth,z.predicted)))
        json_new(f'repeated/replicates/repeat_{repeat:04}.json',dict(repeat=repeat,predictions=rows,
            choices=chosen,fits=s.fits,elapsed=time.monotonic()-started))
        print('repeated nested methods',repeat,'fits',s.fits,'elapsed',round(time.monotonic()-started,1),flush=True)
    f=pd.DataFrame(results)
    assert len(f)>0
    csv_new('repeated/metrics.csv',f)
    summary=[]
    for key,z in f.groupby(['scope','family','method']):
        summary.append(dict(zip(['scope','family','method'],key),repeats=z.repeat.nunique(),
            accuracy_mean=float(z.accuracy.mean()),accuracy_sd=float(z.accuracy.std()),
            macro_f1_mean=float(z.macro_f1.mean()),mid_recall_mean=float(z.recall_mid.mean())))
    csv_new('repeated/summary.csv',summary)
    json_new('repeated/validation.json',dict(repeats=int(f.repeat.max()),seconds=time.monotonic()-started,
        until_utc=args.until_utc,stop_rule='Deadline minus 120 seconds or maximum repetitions, independent of accuracy',
        selection='Full training-person LOPO rerun for each model; group-stratified fourfold outer evaluation',
        warning='Same participants reused. These are split-sensitivity distributions, not independent replication or CIs.'))
    print('Finished',int(f.repeat.max()),'repeats',flush=True)


if __name__=='__main__':
    main()
