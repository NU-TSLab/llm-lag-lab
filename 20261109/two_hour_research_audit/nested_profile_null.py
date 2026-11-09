"""Time-bounded complete-profile randomization with nested hyperparameter selection.
Every replicate is a new file; stopping is wall-clock based, not significance based.
"""
from common import *
import argparse
from datetime import datetime,timezone

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--until-utc',required=True);parser.add_argument('--max-permutations',type=int,default=399);args=parser.parse_args()
    end=datetime.fromisoformat(args.until_utc).timestamp()
    metadata=pd.read_csv(OUT/'data/metadata.csv');ids=sorted(metadata.participant_id.unique());who=np.array([ids.index(x) for x in metadata.participant_id]);q=np.array([int(x[1:])-1 for x in metadata.question_id])
    people_rows={i:np.array(sorted(np.flatnonzero(who==i),key=lambda j:q[j])) for i in range(28)}
    cohorts=metadata.groupby('participant_id').cohort.first().reindex(ids).to_numpy()
    original=np.array([LABELS.index(x) for x in metadata.answer_label]);matrix_file=OUT/'nested_null/scaled_matrices.npz'
    mapping=json.loads((OUT/'nested_null/matrix_map.json').read_text());loaded=np.load(matrix_file)
    matrices={(tuple(x['train']),x['family']):loaded[x['key']] for x in mapping}
    trainsets={};allpeople=tuple(range(28))
    for excluded_count in [1,2]:
        for excluded in itertools.combinations(allpeople,excluded_count):
            train=tuple(p for p in allpeople if p not in excluded);trainsets[train]=np.flatnonzero(np.isin(who,train))
    families=['question_text','question_fusion'];rng=np.random.default_rng(20261109);start=time.monotonic()
    def evaluate(y):
        cache={};out={f:np.zeros((168,3)) for f in families};choices={f:[] for f in families};fits=0
        def prob(train,family,config):
            nonlocal fits
            key=(train,family,config)
            if key not in cache:
                x=matrices[(train,family)];tr=trainsets[train];c,w=CONFIGS[config]
                clf=classifier(c,w).fit(x[tr],y[tr]);assert clf.n_iter_.max()<3000
                pp=clf.predict_proba(x);p=np.zeros_like(pp);p[:,np.asarray(clf.classes_,int)]=pp
                cache[key]=p;fits+=1
            return cache[key]
        for test in allpeople:
            outer=tuple(p for p in allpeople if p!=test)
            for family in families:
                scores=[]
                for config in range(len(CONFIGS)):
                    all_y=[];all_pred=[]
                    for inner_test in outer:
                        train=tuple(p for p in outer if p!=inner_test);ix=people_rows[inner_test]
                        all_y.extend(y[ix]);all_pred.extend(prob(train,family,config)[ix].argmax(1))
                    mm=metric(all_y,all_pred);scores.append((mm['macro_f1'],mm['balanced_accuracy'],mm['accuracy'],-config,config))
                chosen=max(scores)[-1];ix=people_rows[test];out[family][ix]=prob(outer,family,chosen)[ix];choices[family].append(chosen)
        return {f:metric(y,p.argmax(1)) for f,p in out.items()},choices,fits
    observed,choices,fits=evaluate(original)
    actual=pd.read_csv(OUT/'main/metrics.csv')
    for f in families:
        row=actual[(actual.scope=='all28_LOPO')&(actual.stage=='nested')&(actual.family==f)].iloc[0]
        assert row.correct==observed[f]['correct'] and np.isclose(row.macro_f1,observed[f]['macro_f1'])
    json_new('nested_null/observed.json',dict(observed=observed,choices=choices,fits=fits,validated_against_main=True))
    results=[]
    for n in range(1,args.max_permutations+1):
        if datetime.now(timezone.utc).timestamp()>=end-90:break
        y=original.copy()
        for cohort in ['old20','new8']:
            group=np.flatnonzero(cohorts==cohort);source=rng.permutation(group)
            for target,src in zip(group,source):y[people_rows[target]]=original[people_rows[src]]
            for question in range(6):
                ix=np.flatnonzero(np.isin(who,group)&(q==question));assert np.array_equal(np.bincount(y[ix],minlength=3),np.bincount(original[ix],minlength=3))
        tick=time.monotonic();metrics,chosen,fits=evaluate(y)
        row=dict(iteration=n,metrics=metrics,chosen_configs=chosen,fits=fits,seconds=round(time.monotonic()-tick,2),
            label_profile_sha256=hashlib.sha256(y.tobytes()).hexdigest(),elapsed_seconds=round(time.monotonic()-start,2))
        json_new(f'nested_null/replicates/perm_{n:04d}.json',row);results.append(row)
        print(f'complete profile permutation {n}: {row["seconds"]}s; total {row["elapsed_seconds"]}s',flush=True)
    assert results,'No complete permutations'
    summary=dict(completed=len(results),seed=20261109,wall_clock_stop_utc=args.until_utc,elapsed_seconds=round(time.monotonic()-start,2),observed=observed,
        result_scope='6-answer label profiles shuffled within cohorts; same question priors and within-person profiles; full participant nested C/classweight selection rerun.',
        limits=['Fixed feature families; previous VAD/feature discovery and AI grading not replayed.','NOT conditional test of audio given unchanged text-label association.','Already-explored28 participants; not independent final confirmation.'])
    for family in families:
        summary[family]={}
        for stat in ['macro_f1','accuracy']:
            values=np.array([r['metrics'][family][stat] for r in results]);obs=observed[family][stat]
            summary[family][stat]=dict(observed=obs,null_median=float(np.median(values)),null_min=float(values.min()),null_max=float(values.max()),
                exceedances=int(np.sum(values>=obs)),fixed_family_tail_p=float((1+np.sum(values>=obs))/(1+len(values))))
    json_new('nested_null/summary.json',summary)
    csv_new('nested_null/results.csv',[dict(iteration=r['iteration'],family=f,**r['metrics'][f],seconds=r['seconds']) for r in results for f in families])
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
