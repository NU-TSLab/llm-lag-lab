from common import *
from experiment import Experiment,paired_comparisons
import argparse
RHYTHM=['rhythm_entropy','rhythm_power_2to8','envelope_derivative_rms','beat_interval_cv']
POSITION=['within_pause_rate_100chars','boundary_pause_rate_per_clause','post_within_pause_mora_rate_proxy']
def register(e,positions=True):
    r=pd.read_csv(OUT/'step3/answer_rhythm_features.csv').set_index(['participant_id','question_id'])
    keys=pd.MultiIndex.from_tuples(list(zip(e.g['who'],e.g['q'])))
    banks={'rhythm':r.reindex(keys)[RHYTHM].to_numpy(float)}
    if positions:
        p=pd.read_csv(OUT/'step3/answer_position_features.csv').set_index(['participant_id','question_id'])
        banks['position']=p.reindex(keys)[POSITION].to_numpy(float)
        banks['both']=np.c_[banks['rhythm'],banks['position']]
    for base in ['relative_all','separate_valid']:
        for name,values in banks.items():e.extras[base+'__'+name]=dict(base=base,values=values)
    return banks
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--only-rhythm',action='store_true');parser.add_argument('--nested',action='store_true');args=parser.parse_args()
    e=Experiment();banks=register(e,not args.only_rhythm);O=OUT/'step3'/('rhythm_preliminary' if args.only_rhythm else 'evaluation');O.mkdir(exist_ok=True)
    rows=[];choices=[]
    dump(dict(bases=['relative_all','separate_valid'],addition_blocks=['none',*banks],primary_C=.1,nested_C=[.03,.1,.3],
        selection='inside outer training participants only; Accuracy -> Macro-F1 -> fewer new feature columns -> enumerated order',
        outcome='participant paper-test class; six answer probabilities confidence aggregated',
        measurement_status='automatically aligned, not human boundary-validated; exploratory proxy evaluation',
        original_text_features_unchanged=True),O/'protocol.json')
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for k,(train,test) in enumerate(splits(e.meta,scope)):
            p,_=e.infer(train,test,'relative_all','text');rows.extend(probrows(scope,'text',sorted(test),p,e.meta))
            for base in ['relative_all','separate_valid']:
                for mode in ['audio','fusion']:
                    for name in ['none',*banks]:
                        rep=base if name=='none' else base+'__'+name
                        p,_=e.infer(train,test,rep,mode);rows.extend(probrows(scope,mode+'_'+rep,sorted(test),p,e.meta))
            if (k+1)%10==0 or scope=='old20_to_new8':log(f'step3 fixed {scope} {k+1}')
        save(rows,O/'fixed_predictions.csv');save(summarize(pd.DataFrame(rows)),O/'fixed_metrics.csv')
    if args.nested:
        for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
            for k,(train,test) in enumerate(splits(e.meta,scope)):
                # Primary original baseline: do not force the failed separate-input representation.
                for mode in ['audio','fusion']:
                    yy=e.meta.loc[sorted(train),'true_label'].to_numpy();ranking=[]
                    for name in ['none',*banks]:
                        rep='relative_all' if name=='none' else 'relative_all__'+name
                        for C in [.03,.1,.3]:
                            s=metrics(yy,e.inner(train,rep,mode,C))
                            ranking.append(dict(rep=rep,C=C,new_columns=0 if name=='none' else banks[name].shape[1],**s))
                    best=max(enumerate(ranking),key=lambda z:(z[1]['correct'],z[1]['macro_f1'],-z[1]['new_columns'],-z[0]))[1]
                    p,_=e.infer(train,test,best['rep'],mode,best['C'])
                    rows.extend(probrows(scope,'nested_'+mode,sorted(test),p,e.meta,selected_rep=best['rep'],selected_C=best['C']))
                    choices.extend(dict(scope=scope,heldout=','.join(sorted(test)),mode=mode,selected=z is best,**z) for z in ranking)
                if (k+1)%3==0 or scope=='old20_to_new8':
                    log(f'step3 nested {scope} {k+1}');save(rows,O/'predictions.csv');save(choices,O/'inner_candidates.csv')
    pred=pd.DataFrame(rows);save(pred,O/'predictions.csv');save(summarize(pred),O/'metrics.csv');save(choices,O/'inner_candidates.csv');save(paired_comparisons(pred),O/'paired_comparisons.csv')
    refs=pd.read_csv(OUT/'step2/fixed_predictions.csv')
    for method in ['text','audio_relative_all','fusion_relative_all','audio_separate_valid','fusion_separate_valid']:
        z=pred[pred.method==method].merge(refs[refs.method==method],on=['scope','participant_id'],suffixes=('_now','_ref'))
        assert (z.predicted_now==z.predicted_ref).all()
    dump(dict(seconds=time.monotonic()-START,baseline_reproduction=True,participant_disjoint=True,
              added_features=RHYTHM+([] if args.only_rhythm else POSITION),human_validation=False,nested=args.nested),O/'validation.json')
    log('STEP3 EVALUATION DONE');print(summarize(pred).to_string(index=False))
if __name__=='__main__':main()
