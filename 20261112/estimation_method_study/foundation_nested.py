"""Training-only selection among fixed 2026 foundation estimators and LR controls."""
from foundation_engine import *


def main():
    e=FoundationEngine();rows=[];choices=[];inner=[];start=time.monotonic()
    json_new('foundation_nested/protocol.json',dict(methods=FOUNDATION_METHODS,families=['text','fusion'],
        selection='Training-person LOPO MacroF1, balanced accuracy, accuracy, simpler fixed order',
        inputs='same original features and person-level table for foundation estimators and mean LR',
        native_foundation_hyperparameters_fixed=True,external_inference=False))
    for scope in ['old20_to_new8','old20_LOPO','all28_LOPO']:
        pop=tuple(e.d.old) if scope!='all28_LOPO' else tuple(range(28))
        for fold,(train,test) in enumerate(e.d.splits(scope)):
            available=[]
            for family in ['text','fusion']:
                for method in FOUNDATION_METHODS:
                    m=e.inner_score(train,family,method,pop)
                    available.append(dict(family=family,method=method,**m))
                    inner.append(dict(scope=scope,fold=fold,family=family,method=method,**m))
            for selection,pool in [('text_methods',[r for r in available if r['family']=='text']),
                ('fusion_methods',[r for r in available if r['family']=='fusion']),('all_inputs',available)]:
                best=max(pool,key=lambda r:(r['macro_f1'],r['balanced_accuracy'],r['accuracy'],
                    -FOUNDATION_METHODS.index(r['method']),r['family']=='text'))
                actual=e.raw(train,best['family'],best['method'],tuple(set(pop)|set(test)))
                for person in test:
                    pp=actual[person]
                    rows.append(dict(scope=scope,selection=selection,participant_id=e.d.ids[person],
                        truth=LABELS[e.y[person]],predicted=LABELS[pp.argmax()],
                        p_low=pp[0],p_mid=pp[1],p_high=pp[2],
                        selected_family=best['family'],selected_method=best['method']))
                choices.append(dict(scope=scope,fold=fold,selection=selection,
                    selected_family=best['family'],selected_method=best['method'],
                    train_people=';'.join(e.d.ids[p] for p in train),test_people=';'.join(e.d.ids[p] for p in test)))
            if (fold+1)%4==0 or scope=='old20_to_new8':
                print('foundation nested',scope,fold+1,'foundation fits',e.fits,'seconds',round(time.monotonic()-start,1),flush=True)
            csv_new(f'foundation_nested/folds/{scope}_{fold:02}.csv',
                [r for r in rows if r['scope']==scope and r['participant_id'] in {e.d.ids[i] for i in test}])
    f=pd.DataFrame(rows);summary=[]
    for key,z in f.groupby(['scope','selection']):summary.append(dict(zip(['scope','selection'],key),
        **metric([LABELS.index(a) for a in z.truth],[LABELS.index(a) for a in z.predicted])))
    csv_new('foundation_nested/predictions.csv',rows);csv_new('foundation_nested/choices.csv',choices)
    csv_new('foundation_nested/inner_scores.csv',inner);csv_new('foundation_nested/metrics.csv',summary)
    json_new('foundation_nested/validation.json',dict(seconds=time.monotonic()-start,fits=e.fits,
        network_attempts=e.network_attempts,strict_person_exclusion=True,
        note='Previously chosen VAD/features remain exploratory; nested choice does not undo that history.'))
    print(pd.DataFrame(summary).to_string(index=False),flush=True)


if __name__=='__main__':main()
