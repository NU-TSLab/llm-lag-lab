from common import *
from experiment import Experiment,paired_comparisons
import argparse,joblib
O=OUT/'step2';O.mkdir(exist_ok=True)
REPS=['relative_all','raw','relative_valid','difference_valid','separate_valid','baseline_only']
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--nested',action='store_true');args=parser.parse_args()
    e=Experiment();rows=[];answers=[];choices=[];sources=[a.r.OUT/'input_snapshot.csv',a.r.OUT/'energy_cache.npz',a.r.OUT/'recording_map.csv']
    hashes={str(p.relative_to(ROOT)):a.m.sha256(p) for p in sources}
    dump(dict(stage=2,features=a.r.F,representations=REPS,baseline_covariates='run mean and internal speech ratio only; baseline onset excluded because elicitation not comparable',
        fixed_model='LR C=.1 balanced L2 median imputer RobustScaler',nested_C=[.03,.1,.3],
        nested_representations=['relative_all','raw','relative_valid','separate_valid'],
        question_centering='training question median on answer-derived columns only; baseline columns not question centered',
        evaluation=['old20_LOPO','all28_LOPO','old20_to_new8'],aggregation='existing confidence weighted six-answer probabilities',
        no_new8_selection=True,warning='all28/new8 previously explored; not independent confirmation',source_hashes=hashes),O/'protocol.json')
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for k,(train,test) in enumerate(splits(e.meta,scope)):
            test=sorted(test)
            for mode,rep in [('text','relative_all')]+[(m,r) for m in ['audio','fusion'] for r in REPS]:
                p,ans=e.infer(train,test,rep,mode)
                method='text' if mode=='text' else mode+'_'+rep
                rows.extend(probrows(scope,method,test,p,e.meta))
                for pid,pp in zip(test,ans):
                    for q,z in zip(e.qs,pp):answers.append(dict(scope=scope,method=method,participant_id=pid,question_id=q,
                        truth=e.meta.loc[pid,'true_label'],predicted=LABELS[z.argmax()],p_low=z[0],p_mid=z[1],p_high=z[2]))
            if (k+1)%5==0 or scope=='old20_to_new8':log(f'fixed {scope} {k+1}')
        save(rows,O/'fixed_predictions.csv');save(summarize(pd.DataFrame(rows)),O/'fixed_metrics.csv')
    refs=pd.read_csv(ROOT/'20261105/selective_audio_gate/participant_predictions.csv')
    for mode,ref in [('text','text'),('audio_relative_all','audio'),('fusion_relative_all','early_fusion_reference')]:
        z=pd.DataFrame(rows);z=z[z.method==mode].merge(refs[refs.method==ref],on=['scope','participant_id'],suffixes=('_new','_ref'),validate='one_to_one')
        assert (z.predicted_new==z.predicted_ref).all()
        assert np.max(abs(z[['p_low_new','p_mid_new','p_high_new']].to_numpy()-z[['p_low_ref','p_mid_ref','p_high_ref']].to_numpy()))<1e-10
    if args.nested:
        for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
            for k,(train,test) in enumerate(splits(e.meta,scope)):
                for mode in ['audio','fusion']:
                    yy=e.meta.loc[sorted(train),'true_label'].to_numpy();ranking=[]
                    for rep in ['relative_all','raw','relative_valid','separate_valid']:
                        for C in [.03,.1,.3]:
                            ss=metrics(yy,e.inner(train,rep,mode,C));ranking.append(dict(rep=rep,C=C,**ss))
                    best=max(enumerate(ranking),key=lambda v:(v[1]['correct'],v[1]['macro_f1'],-v[0]))[1]
                    p,_=e.infer(train,test,best['rep'],mode,best['C'])
                    rows.extend(probrows(scope,'nested_'+mode,sorted(test),p,e.meta,selected_rep=best['rep'],selected_C=best['C']))
                    for c in ranking:choices.append(dict(scope=scope,heldout=','.join(sorted(test)),mode=mode,selected=c is best,**c))
                if (k+1)%3==0 or scope=='old20_to_new8':
                    log(f'nested {scope} {k+1} cache={len(e.cache)}');save(rows,O/'predictions.csv');save(choices,O/'inner_candidates.csv')
    pred=pd.DataFrame(rows);save(pred,O/'predictions.csv');save(answers,O/'answer_predictions.csv');save(summarize(pred),O/'metrics.csv')
    save(paired_comparisons(pred),O/'paired_comparisons.csv');save(choices,O/'inner_candidates.csv')
    assert all(a.m.sha256(ROOT/p)==h for p,h in hashes.items())
    dump(dict(seconds=time.monotonic()-START,existing_predictions_exactly_reproduced=True,input_hashes_unchanged=True,
        participant_disjoint=True,nested=args.nested),O/'validation.json')
    log('STEP2 DONE');print(summarize(pred).to_string(index=False))
if __name__=='__main__':main()
