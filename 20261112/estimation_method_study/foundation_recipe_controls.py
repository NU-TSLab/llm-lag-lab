"""Fixed full-vs-Fast, native-preprocessing, and small ensemble controls."""
from foundation_engine import *


def main():
    e=FoundationEngine();s=e.s
    fast=json.loads((OUT/'foundation/tabpfn_local_checkpoint.json').read_text())
    full=json.loads((OUT/'foundation/tabpfn_full_weights.json').read_text())
    assert sha(full['path'])==full['sha256']
    specs=[('fast_shared4',fast['path'],True,4,False),('fast_native4',fast['path'],False,4,False),
           ('fast_native8',fast['path'],False,8,False),('fast_native8_balanced',fast['path'],False,8,True),
           ('full_shared4',full['path'],True,4,False),('full_native8',full['path'],False,8,False)]
    json_new('recipes/protocol.json',dict(specs=[dict(method=n,shared_RobustScaler=b,estimators=k,balance_probabilities=c) for n,p,b,k,c in specs],
        purpose='Avoid weakening the latest model by using only Fast, only4 ensemble members, or an external scaler the authors do not require.',
        fixed_before_evaluation=True,main_model_target='original person P',tuning_on_new8=False,
        caveat='Finite exploratory recipe comparison; selecting the best outer result afterward is not independent performance.'))
    models={name:TabPFNClassifier(n_estimators=count,model_path=path,device='cpu',random_state=42,
        balance_probabilities=balanced,n_preprocessing_jobs=1) for name,path,scaled,count,balanced in specs}
    rows=[];start=time.monotonic()
    for scope in ['old20_to_new8','old20_LOPO','all28_LOPO']:
        for fold,(train,test) in enumerate(e.d.splits(scope)):
            for family in ['text','audio','fusion']:
                raw=e.d.inputs(train,family)
                mean=np.array([raw[e.d.person_rows[i]].mean(0) for i in range(28)])
                native=SimpleImputer(strategy='median').fit(mean[list(train)]).transform(mean)
                shared=s.matrix(train,family)
                for method,path,scaled,count,balanced in specs:
                    x=shared if scaled else native;model=models[method];model.fit(x[list(train)],e.y[list(train)])
                    for person in test:
                        pp=np.zeros(3);pp[np.asarray(model.classes_,int)]=model.predict_proba(x[[person]])[0]
                        rows.append(dict(scope=scope,family=family,method=method,participant_id=e.d.ids[person],
                            truth=LABELS[e.y[person]],predicted=LABELS[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2]))
            if (fold+1)%7==0 or scope=='old20_to_new8':print('Foundation recipes',scope,fold+1,'seconds',round(time.monotonic()-start,1),flush=True)
    f=pd.DataFrame(rows);summary=[]
    for key,z in f.groupby(['scope','family','method']):summary.append(dict(zip(['scope','family','method'],key),
        **metric([LABELS.index(a) for a in z.truth],[LABELS.index(a) for a in z.predicted])))
    csv_new('recipes/predictions.csv',rows);csv_new('recipes/metrics.csv',summary)
    json_new('recipes/validation.json',dict(seconds=time.monotonic()-start,network_attempts=e.network_attempts,
        all_methods_same_preliminary_features=True,no_heldout_people_in_fit=True))
    print(pd.DataFrame(summary).query("family=='fusion'")[['scope','method','correct','macro_f1']].to_string(index=False),flush=True)


if __name__=='__main__':main()
