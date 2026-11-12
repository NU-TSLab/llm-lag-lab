"""Difficulty-weighted scoring and fixed-model validation, preserving all originals."""
import os,sys,time,warnings,importlib.util,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
os.environ['GRANULARITY_OUTPUT_DIR']=str(HERE)
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
sys.path.insert(0,str(HERE.parent/'hierarchical_class_granularity'))
from experiment import *
from scipy.stats import spearmanr

MODELS=['text','audio3','fusion3','audio1','fusion1']
SCHEMES=['original','weighted_all28','weighted_train_only']


def scoring(X,reference):
    # Laplace-smoothed item success probability. Inverse weights remain finite
    # even if an item has no correct responses in a particular training fold.
    c=X[list(reference)].sum(0);n=len(reference);p=(c+1)/(n+2)
    w=1/p;points=100*w/w.sum();score=X@points
    return score,np.searchsorted([36.,56.],score,side='right'),points,p


def predict_model(X,trainrows,testrows,y_people,who):
    y=y_people[who[trainrows]];counts=np.bincount(y,minlength=3);present=np.flatnonzero(counts)
    sample_weight=len(y)/(len(present)*counts[y]);assert np.isclose(sample_weight.sum(),len(y))
    if len(present)==1:
        p=np.zeros((len(testrows),3));p[:,present[0]]=1
        return p,True,0,present
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model=classifier(.1,None).fit(X[trainrows],y,sample_weight=sample_weight)
    p=np.zeros((len(testrows),3));p[:,model.classes_]=model.predict_proba(X[testrows])
    ok=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
    return p,ok,int(model.n_iter_.max()),present


def aggregate_batch(raw,n_people):
    p=raw.reshape(n_people,6,3);ordered=np.sort(p,axis=2);w=np.maximum(ordered[:,:,-1]-ordered[:,:,-2],.05);w/=w.sum(1,keepdims=True)
    q=(w[:,:,None]*p).sum(1)
    assert np.allclose(q.sum(1),1)
    return q


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--trials',type=int,default=20000)
    parser.add_argument('--single-feature',choices=['continuous','ratio'],default='continuous');args=parser.parse_args()
    start=time.monotonic();d=Data();N=args.trials
    protected=pd.read_csv(HERE.parent/'hierarchical_class_granularity/protected_before.csv')
    assert all(sha(r.path)==r.sha256 for r in protected.itertuples())
    spec=importlib.util.spec_from_file_location('readonly_item_weight_paper',ROOT/'20261023/oral_answer_paper_proxy/evaluate.py')
    paper=importlib.util.module_from_spec(spec);spec.loader.exec_module(paper);records,discrepancies=paper.load_paper()
    itemmap={r['participant_id']:np.array([r['items'][i] for i in range(1,26)]) for r in records}
    X=np.array([itemmap[pid] for pid in d.ids]);assert np.array_equal(4*X.sum(1),d.scores)
    rawidmap=json.loads((ROOT/'20261022/onset_fluency_validation/private/id_map.json').read_text());rawids={pid:raw for raw,pid in rawidmap.items()}
    global_score,global_y,points,p=scoring(X,range(28));items=[]
    total=X.sum(1)
    for j in range(25):
        rest=total-X[:,j];discrimination=np.corrcoef(X[:,j],rest)[0,1] if X[:,j].std()>0 and rest.std()>0 else np.nan
        items.append(dict(item=j+1,n_correct=int(X[:,j].sum()),n_people=28,observed_correct_rate=X[:,j].mean(),smoothed_correct_rate=p[j],
            raw_weight=1/p[j],points=points[j],corrected_item_total_correlation=discrimination,
            negative_discrimination=bool(discrimination<0)))
    csv_new('問題別正答率と新配点.csv',items)
    newscore=[]
    for i,pid in enumerate(d.ids):
        row=dict(participant_id=pid,参加者ID=rawids[pid],cohort=d.cohort[i],元点数=d.scores[i],元クラスタ=LABELS[d.coarse[i]],
            再採点点数=global_score[i],新クラスタ=LABELS[global_y[i]],ラベル変更=bool(global_y[i]!=d.coarse[i]),
            **{f'問{j+1}_正誤':int(X[i,j]) for j in range(25)},**{f'問{j+1}_獲得点':X[i,j]*points[j] for j in range(25)})
        newscore.append(row)
    csv_new('再採点_全28名.csv',newscore)
    json_new('protocol.json',dict(sheet='★考慮無し',item_count=25,people=28,
        weight='p_j=(correct_in_reference+1)/(n_reference+2); w_j=1/p_j; points_j=100*w_j/sum(w)',
        justification='Monotone harder-item higher score; smoothing avoids infinite weights in zero-correct training subsets; not IRT or validated ability scale',
        class_boundaries=[36,56],rounding='Classify with unrounded float scores, boundary goes to upper class',
        original='unmodified formal workbook score4*correct',single_feature=args.single_feature,
        single_feature_correction='same train-only baseline stabilized relative change and question-median correction as audio3; only other audio columns removed',
        main='all28-derived weighted score labels frozen; item scoring uses evaluation responses so descriptive cohort-normed validation',
        strict_sensitivity='derive weights from current training subjects only, use same weights for training and test score labels',
        models=MODELS,schemes=SCHEMES,trials=N,
        holdout='same first N distinct random22/6 splits as prior20k; no redraw or new optimization',
        fixed_classifier='L2 multinomial LR C=.1 class balanced among present train classes, maxiter3000',
        missing_class='Keep full3 output; unseen training class probability0. Constant predictor if only one training class.',
        limitations='New scoring changes target and class balance; accuracy gain is not evidence of better measurement or independent generalization.',
        old_score_discrepancies=discrepancies))
    if args.single_feature=='ratio':
        final_protocol=json.loads((HERE/'protocol.json').read_text());final_protocol['single_feature']='internal_speech_ratio'
        json_new('protocol_final.json',final_protocol)
    suffix='_ratio_final' if args.single_feature=='ratio' else ''
    csv_new('正誤行列_匿名.csv',[dict(participant_id=d.ids[i],**{f'item{j+1}':int(X[i,j]) for j in range(25)}) for i in range(28)])
    old=np.load(HERE.parent/'repeated_holdout22_6/predictions_and_models.npz');assert N<=len(old['test_people']) and list(old['person_ids'])==d.ids
    old_probabilities=old['probabilities']  # Decompress once, not on every model/fold.
    refloo=pd.read_csv(HERE.parent/'hierarchical_class_granularity/participant_predictions.csv')
    from experiment import a
    feature_name='continuous_speech_mean_seconds' if args.single_feature=='continuous' else 'internal_speech_ratio'
    audio_index=list(a.r.F).index(feature_name)
    scopes=[('LOPO28',[(tuple(i for i in range(28) if i!=te),(te,)) for te in range(28)]),
        ('holdout22_6',[(tuple(tr),tuple(te)) for tr,te in zip(old['train_people'][:N],old['test_people'][:N])])]
    timing=[];fitcounts={};all_converged=True
    for scope,folds in scopes:
        nte=1 if scope=='LOPO28' else 6
        probs=np.zeros((len(folds),3,5,nte,3));truth=np.zeros((len(folds),3,nte),int);tests=np.zeros((len(folds),nte),int)
        scores=np.zeros((len(folds),3,28));labels=np.zeros((len(folds),3,28),int);item_points=np.zeros((len(folds),25));support=np.zeros((len(folds),3,3),int)
        majority=np.zeros((len(folds),3),int);missing_test=np.zeros((len(folds),3,nte),bool);itermax=0;fits=0;cached=0;t0=time.monotonic()
        for b,(tr,te) in enumerate(folds):
            assert len(tr)==(27 if scope=='LOPO28' else 22) and not set(tr)&set(te)
            trrows=d.rows(tr);terows=np.concatenate([d.person_rows[i] for i in te]);tests[b]=te
            fs,fy,fp,smoothed=scoring(X,tr);item_points[b]=fp
            score_modes=[d.scores,global_score,fs];label_modes=[d.coarse,global_y,fy]
            for s in range(3):
                scores[b,s]=score_modes[s];labels[b,s]=label_modes[s];truth[b,s]=label_modes[s][list(te)]
                support[b,s]=np.bincount(label_modes[s][list(tr)],minlength=3);majority[b,s]=support[b,s].argmax()
                missing_test[b,s]=support[b,s][truth[b,s]]==0
            text=d.matrix(tr,'text');audio=d.matrix(tr,'audio');fusion=d.matrix(tr,'fusion')
            matrices=[text,audio,fusion,audio[:,[audio_index]],np.c_[text,audio[:,[audio_index]]]]
            cache={}
            for s,y in enumerate(label_modes):
                for f,xx in enumerate(matrices):
                    key=(f,tuple(y[list(tr)]))
                    if key in cache:probs[b,s,f]=cache[key];cached+=1;continue
                    if s==0 and f<3:
                        if scope=='holdout22_6':q=old_probabilities[b,f]
                        else:
                            r=refloo[(refloo.scope=='all28_LOPO')&(refloo.model=='nominal')&(refloo.spec=='k3')&(refloo.stage=='fixed')&(refloo.family==FAMILIES[f])]
                            q=r.set_index('participant_id').loc[[d.ids[i] for i in te],['p_low','p_mid','p_high']].to_numpy()
                    else:
                        raw,ok,nit,present=predict_model(xx,trrows,terows,y,d.who);q=aggregate_batch(raw,nte)
                        fits+=1;all_converged&=ok;itermax=max(itermax,nit)
                    probs[b,s,f]=q;cache[key]=q
            d.matrices.clear()
            if (b+1)%500==0 or b+1==len(folds):
                elapsed=time.monotonic()-t0
                print(scope,b+1,'/',len(folds),'fits',fits,'reuse',cached,'seconds',round(elapsed,1),'ETA',round(elapsed/(b+1)*(len(folds)-b-1),1),flush=True)
        with new_path(f'{scope}_predictions{suffix}.npz').open('xb') as out:
            np.savez_compressed(out,probabilities=probs,test_people=tests,truth=truth,all_scores=scores,all_labels=labels,
                training_item_points=item_points,training_support=support,majority_prediction=majority,
                test_class_absent_from_training=missing_test,schemes=np.array(SCHEMES),models=np.array(MODELS),person_ids=np.array(d.ids))
        assert np.isfinite(probs).all() and np.allclose(probs.sum(-1),1)
        timing.append(dict(scope=scope,folds=len(folds),actual_new_fits=fits,reused_within_fold_predictions=cached,seconds=time.monotonic()-t0,maximum_iterations=itermax))
        fitcounts[scope]=fits
    assert all_converged
    assert all(sha(r.path)==r.sha256 for r in protected.itertuples())
    json_new('validation_training'+suffix+'.json',dict(formal_scores_reproduced=True,source_files_unchanged=len(protected),all_new_fits_converged=True,
        fitcounts=fitcounts,all_probabilities_normalized=True,no_original_labels_changed=True,
        warning='all28 weighted label construction is descriptive; train-only scoring output is separate'))
    json_new('timing'+suffix+'.json',dict(scopes=timing,total_seconds=time.monotonic()-start))
    print('FINISHED',json.dumps(timing),flush=True)


if __name__=='__main__':main()
