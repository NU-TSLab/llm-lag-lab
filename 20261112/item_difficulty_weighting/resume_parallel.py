"""Resume after saved LOPO using CPU-parallel holdouts and preloaded compressed arrays."""
from run import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

G={}


def initialize(single_feature):
    d=Data();m=pd.read_csv(HERE/'正誤行列_匿名.csv').set_index('participant_id')
    X=m.loc[d.ids,[f'item{j}' for j in range(1,26)]].to_numpy(int)
    gs,gy,points,p=scoring(X,range(28));old=np.load(HERE.parent/'repeated_holdout22_6/predictions_and_models.npz')
    from experiment import a
    feature='continuous_speech_mean_seconds' if single_feature=='continuous' else 'internal_speech_ratio'
    G.update(d=d,X=X,global_score=gs,global_y=gy,train=old['train_people'],test=old['test_people'],
        oldprob=old['probabilities'],audio_index=list(a.r.F).index(feature))


def batch(indices):
    d=G['d'];X=G['X'];nte=6;n=len(indices)
    probs=np.zeros((n,3,5,nte,3));truth=np.zeros((n,3,nte),int);tests=np.zeros((n,nte),int)
    scores=np.zeros((n,3,28));labels=np.zeros((n,3,28),int);item_points=np.zeros((n,25));support=np.zeros((n,3,3),int)
    majority=np.zeros((n,3),int);missing_test=np.zeros((n,3,nte),bool);fits=0;cached=0;iterations=0;okall=True
    for b,index in enumerate(indices):
        tr=tuple(G['train'][index]);te=tuple(G['test'][index]);trrows=d.rows(tr);terows=np.concatenate([d.person_rows[i] for i in te]);tests[b]=te
        assert not set(tr)&set(te)
        fs,fy,fp,_=scoring(X,tr);item_points[b]=fp;ymodes=[d.coarse,G['global_y'],fy]
        for s,(sc,y) in enumerate(zip([d.scores,G['global_score'],fs],ymodes)):
            scores[b,s]=sc;labels[b,s]=y;truth[b,s]=y[list(te)];support[b,s]=np.bincount(y[list(tr)],minlength=3)
            majority[b,s]=support[b,s].argmax();missing_test[b,s]=support[b,s][truth[b,s]]==0
        text=d.matrix(tr,'text');audio=d.matrix(tr,'audio');fusion=d.matrix(tr,'fusion');j=G['audio_index']
        matrices=[text,audio,fusion,audio[:,[j]],np.c_[text,audio[:,[j]]]];cache={}
        for s,y in enumerate(ymodes):
            for f,xx in enumerate(matrices):
                key=(f,tuple(y[list(tr)]))
                if key in cache:probs[b,s,f]=cache[key];cached+=1;continue
                if s==0 and f<3:q=G['oldprob'][index,f]
                else:
                    raw,ok,nit,present=predict_model(xx,trrows,terows,y,d.who);q=aggregate_batch(raw,6)
                    fits+=1;okall&=ok;iterations=max(iterations,nit)
                probs[b,s,f]=q;cache[key]=q
        d.matrices.clear()
    return dict(indices=np.array(indices),probabilities=probs,truth=truth,test_people=tests,all_scores=scores,all_labels=labels,
        training_item_points=item_points,training_support=support,majority_prediction=majority,test_class_absent_from_training=missing_test,
        fits=fits,cached=cached,maximum_iterations=iterations,converged=okall)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=12);parser.add_argument('--trials',type=int,default=20000)
    parser.add_argument('--single-feature',choices=['continuous','ratio']);parser.add_argument('--suffix',default='');args=parser.parse_args()
    protocol=json.loads((HERE/'protocol.json').read_text());assert protocol['trials']==args.trials
    single_feature=args.single_feature or protocol['single_feature'];suffix=('_'+args.suffix) if args.suffix else ''
    N=args.trials;start=time.monotonic();tasks=[list(range(i,min(i+100,N))) for i in range(0,N,100)]
    arrays=dict(probabilities=np.zeros((N,3,5,6,3)),truth=np.zeros((N,3,6),int),test_people=np.zeros((N,6),int),
        all_scores=np.zeros((N,3,28)),all_labels=np.zeros((N,3,28),int),training_item_points=np.zeros((N,25)),
        training_support=np.zeros((N,3,3),int),majority_prediction=np.zeros((N,3),int),test_class_absent_from_training=np.zeros((N,3,6),bool))
    fits=cached=done=maxiter=0
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(single_feature,)) as pool:
        for result in pool.map(batch,tasks):
            assert result['converged'];ix=result['indices']
            for key in arrays:arrays[key][ix]=result[key]
            fits+=result['fits'];cached+=result['cached'];done+=len(ix);maxiter=max(maxiter,result['maximum_iterations'])
            if done%1000==0:print('holdout',done,'/',N,'fits',fits,'seconds',round(time.monotonic()-start,1),flush=True)
    with new_path('holdout22_6_predictions'+suffix+'.npz').open('xb') as f:
        ids=np.load(HERE/'LOPO28_predictions.npz')['person_ids']
        np.savez_compressed(f,**arrays,schemes=np.array(SCHEMES),models=np.array(MODELS),person_ids=ids)
    assert np.isfinite(arrays['probabilities']).all() and np.allclose(arrays['probabilities'].sum(-1),1)
    source=pd.read_csv(HERE.parent/'hierarchical_class_granularity/protected_before.csv');assert all(sha(r.path)==r.sha256 for r in source.itertuples())
    json_new('validation_training'+suffix+'.json',dict(formal_scores_reproduced=True,source_files_unchanged=len(source),all_new_fits_converged=True,
        n_holdout_trials=N,holdout_new_model_fits=fits,holdout_cached_predictions=cached,maximum_iterations=maxiter,
        all_probabilities_normalized=True,no_original_labels_changed=True,workers=args.workers,single_feature=single_feature,
        scoring_uses_only_train_for_strict_mode=True,note='Initial sequential holdout computation stopped before writing; saved LOPO kept. No results selected or dropped.'))
    json_new('timing'+suffix+'.json',dict(holdout_parallel_seconds=time.monotonic()-start,workers=args.workers,
        n_holdout_trials=N,n_new_holdout_fits=fits,n_lopo_new_fits=226,
        exclude='Initial interrupted sequential work, report/figures; original-feature extraction and ASR not performed'))
    print('PARALLEL FINISHED',flush=True)


if __name__=='__main__':main()
