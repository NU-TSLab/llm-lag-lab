"""Time-bounded, cohort-preserving participant-label randomization with full nested selection."""
from common import *
from participant_target_control import aggregate
from datetime import datetime,timezone
import argparse

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--until-utc',required=True);parser.add_argument('--max-permutations',type=int,default=199);args=parser.parse_args()
    end=datetime.fromisoformat(args.until_utc).timestamp();d=Data();allpeople=tuple(range(28));yr=np.array([LABELS.index(x) for x in d.g['d'].true_label]);py=np.array([yr[d.person_rows[p][0]] for p in allpeople])
    mapping=json.loads((OUT/'nested_null/matrix_map.json').read_text());loaded=np.load(OUT/'nested_null/scaled_matrices.npz')
    matrices={(tuple(x['train']),x['family'].replace('question_','')):loaded[x['key']][:,6:] for x in mapping}
    for train in [tuple(range(1,28)),tuple(range(2,28)),tuple(i for i in range(28) if i not in [3,21])]:
        for family in ['text','fusion']:assert np.allclose(matrices[(train,family)],d.matrix(train,family))
    trainsets={}
    for excluded_count in [1,2]:
        for excluded in itertools.combinations(allpeople,excluded_count):
            train=tuple(p for p in allpeople if p not in excluded);trainsets[train]=d.rows(train)
    families=['text','fusion'];rng=np.random.default_rng(2026110905);start=time.monotonic()
    def evaluate(person_y):
        y=person_y[d.who];cache={};out={f:np.zeros((28,3)) for f in families};choice={f:[] for f in families};fits=0
        def probability(train,family,config):
            nonlocal fits
            key=(train,family,config)
            if key not in cache:
                x=matrices[(train,family)];tr=trainsets[train];c,w=CONFIGS[config];clf=classifier(c,w).fit(x[tr],y[tr]);assert clf.n_iter_.max()<3000
                pp=clf.predict_proba(x);p=np.zeros_like(pp);p[:,np.asarray(clf.classes_,int)]=pp;cache[key]=p;fits+=1
            return cache[key]
        for test in allpeople:
            outer=tuple(p for p in allpeople if p!=test)
            for family in families:
                scores=[]
                for config in range(len(CONFIGS)):
                    prediction=[]
                    for inner_test in outer:
                        tr=tuple(p for p in outer if p!=inner_test);prediction.append(int(aggregate(probability(tr,family,config)[d.person_rows[inner_test]]).argmax()))
                    mm=metric(person_y[list(outer)],prediction);scores.append((mm['macro_f1'],mm['balanced_accuracy'],mm['accuracy'],-config,config))
                selected=max(scores)[-1];out[family][test]=aggregate(probability(outer,family,selected)[d.person_rows[test]]);choice[family].append(selected)
        return {f:metric(person_y,p.argmax(1)) for f,p in out.items()},choice,fits
    observed,choices,fits=evaluate(py)
    reference=pd.read_csv(OUT/'participant/metrics.csv')
    for family in families:
        actual=reference[(reference.scope=='all28_LOPO')&(reference.stage=='nested')&(reference.family==family)].iloc[0]
        assert observed[family]['correct']==actual.correct and np.isclose(observed[family]['macro_f1'],actual.macro_f1)
    json_new('participant_null/observed.json',dict(observed=observed,choices=choices,fits=fits,validated=True))
    results=[]
    for iteration in range(1,args.max_permutations+1):
        if datetime.now(timezone.utc).timestamp()>=end-90:break
        y=py.copy()
        for group in [d.old,d.new]:y[group]=py[rng.permutation(group)]
        tick=time.monotonic();mm,choices,fits=evaluate(y);row=dict(iteration=iteration,metrics=mm,seconds=time.monotonic()-tick,fits=fits)
        json_new(f'participant_null/replicates/perm_{iteration:04d}.json',row);results.append(row)
        print('participant null',iteration,round(time.monotonic()-start,1),flush=True)
    summary=dict(completed=len(results),seed=2026110905,observed=observed,seconds=time.monotonic()-start,wall_clock_stop_utc=args.until_utc,
        limits=['Within-cohort participant labels permuted. Full nested C/classweight rerun.','Past VAD/feature selection and aggregation discovery not replayed.','Absolute fixed-family association, not proof that audio adds information conditional on text.'])
    for family in families:
        values=np.array([r['metrics'][family]['macro_f1'] for r in results]);obs=observed[family]['macro_f1'];summary[family]=dict(observed_f1=obs,null_median=float(np.median(values)),null_max=float(values.max()),exceedances=int((values>=obs).sum()),tail_p=float((1+(values>=obs).sum())/(len(values)+1)))
    json_new('participant_null/summary.json',summary);csv_new('participant_null/results.csv',[dict(iteration=r['iteration'],family=f,**r['metrics'][f]) for r in results for f in families]);print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
