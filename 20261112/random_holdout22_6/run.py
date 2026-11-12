"""One random person-disjoint 22/6 holdout. No tuning or redraw."""
import os,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
os.environ['GRANULARITY_OUTPUT_DIR']=str(HERE)
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
sys.path.insert(0,str(HERE.parent/'hierarchical_class_granularity'))
started=time.perf_counter()
from experiment import *


def main():
    load_start=time.perf_counter();d=Data();loaded=time.perf_counter()
    seed=2026111201;order=np.random.default_rng(seed).permutation(28)
    train=tuple(sorted(order[:22]));test=tuple(sorted(order[22:]));assert not set(train)&set(test)
    split=[]
    for i in range(28):split.append(dict(participant_id=d.ids[i],cohort=d.cohort[i],official_score=d.scores[i],truth=LABELS[d.coarse[i]],role='train' if i in train else 'test'))
    json_new('protocol.json',dict(seed=seed,split='single unstratified random permutation of28; first22 train last6 test; NO redraw',
        train=[d.ids[i] for i in train],test=[d.ids[i] for i in test],model='L2 multinomial LR C=.1 original3 balanced weights',
        families=FAMILIES,aggregation='six-answer top2-margin weighted mean floor=.05',
        caution='Fixed features and VAD historically selected using same28. This is not pristine independent confirmation.'))
    csv_new('split.csv',split);e=Experiment(d);pred=[];summary=[];answer=[];times=[]
    for family in FAMILIES:
        t0=time.perf_counter();fit=e.predict(train,family,'nominal','k3',.1,'original3')
        for i in test:
            rr=pool(fit['p'][d.person_rows[i]],[0,1,2]);q=rr['three']
            pred.append(dict(family=family,participant_id=d.ids[i],truth=LABELS[d.coarse[i]],predicted=LABELS[q.argmax()],
                official_score=d.scores[i],correct=bool(q.argmax()==d.coarse[i]),p_low=q[0],p_mid=q[1],p_high=q[2]))
            for j,w in enumerate(rr['weights']):answer.append(dict(family=family,participant_id=d.ids[i],question_id=j+1,weight=w))
        z=pd.DataFrame(pred);z=z[z.family==family];mm=metrics([LABELS.index(s) for s in z.truth],[LABELS.index(s) for s in z.predicted])
        summary.append(dict(family=family,**mm));times.append(dict(family=family,fit_and_predict_seconds=time.perf_counter()-t0))
    end=time.perf_counter()
    csv_new('predictions.csv',pred);csv_new('metrics.csv',summary);csv_new('answer_weights.csv',answer);csv_new('fit_audit.csv',e.audits)
    timing=dict(import_seconds=load_start-started,data_loading_seconds=loaded-load_start,models=times,
        analysis_seconds=end-load_start,total_compute_including_import_seconds=end-started,
        note='Uses existing extracted audio/text features. Does not include fresh ASR, feature extraction, or manual reporting/plotting.')
    json_new('timing.json',timing)
    assert all(r['converged'] for r in e.audits)
    # Existing old data/results are protected from modifications.
    protected=pd.read_csv(HERE.parent/'hierarchical_class_granularity/protected_before.csv')
    assert all(sha(r.path)==r.sha256 for r in protected.itertuples())
    json_new('validation.json',dict(disjoint=True,n_train=22,n_test=6,n_train_answers=132,n_test_answers=36,
        n_fits=e.fits,all_converged=True,protected_files_unchanged=len(protected),no_redraw=True,preprocessing_train_only=True))
    print(pd.DataFrame(split).query("role=='test'").to_string(index=False))
    print(pd.DataFrame(summary).to_string(index=False));print(pd.DataFrame(pred).to_string(index=False));print(timing)


if __name__=='__main__':main()
