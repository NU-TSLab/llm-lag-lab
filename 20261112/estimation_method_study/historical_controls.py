"""Strong past controls must not be omitted: uncorrected single-run person-level LR."""
from foundation_engine import *


def main():
    e=FoundationEngine();rows=[];start=time.monotonic()
    paths=[ROOT/'20261029/run_mean_only/検証報告.md',ROOT/'20261103/four_stage_verification/①_基準音声補正_報告.md']
    csv_new('controls/readonly_sources.csv',[dict(path=str(p),sha256=sha(p)) for p in paths])
    raw_run=e.d.v[e.d.g['aidx'],1]
    person_run=np.array([raw_run[e.d.person_rows[i]].mean() for i in range(28)])[:,None]
    text=np.array([e.d.text[e.d.person_rows[i]].mean(0) for i in range(28)])
    json_new('controls/protocol.json',dict(raw_run_index=1,same_VAD_as_main=True,question_correction=False,
        baseline_correction=False,views=['raw_run','text_raw_run'],
        models=['LR C=.1 balanced sample_weight1','LR same sample_weight6','TabPFN3.5Fast class'],
        why='Past raw-run mean LR reached7/8; do not claim improvement against only weaker baselines.'))
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for fold,(train,test) in enumerate(e.d.splits(scope)):
            tr=list(train)
            for view,raw in [('raw_run',person_run),('text_raw_run',np.c_[text,person_run])]:
                x=make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(raw[tr]).transform(raw)
                for method in ['lr_person_weight1','lr_person_weight6','tabpfn35fast_class']:
                    if method.startswith('lr'):
                        weight=1. if method.endswith('1') else 6.
                        model=classifier().fit(x[tr],e.y[tr],sample_weight=np.repeat(weight,len(tr)))
                    else:
                        model=e.models['tabpfn35fast_class'];model.fit(x[tr],e.y[tr])
                    for person in test:
                        rawp=model.predict_proba(x[[person]])[0];pp=np.zeros(3);pp[np.asarray(model.classes_,int)]=rawp
                        rows.append(dict(scope=scope,view=view,method=method,participant_id=e.d.ids[person],
                            truth=LABELS[e.y[person]],predicted=LABELS[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2]))
    f=pd.DataFrame(rows);summary=[]
    for key,z in f.groupby(['scope','view','method']):summary.append(dict(zip(['scope','view','method'],key),
        **metric([LABELS.index(v) for v in z.truth],[LABELS.index(v) for v in z.predicted])))
    result=pd.DataFrame(summary)
    expected=result[(result.view=='raw_run')&(result.method=='lr_person_weight1')].set_index('scope')
    assert expected.loc['old20_LOPO','correct']==10 and expected.loc['all28_LOPO','correct']==18 and expected.loc['old20_to_new8','correct']==7
    csv_new('controls/predictions.csv',rows);csv_new('controls/metrics.csv',result)
    json_new('controls/validation.json',dict(historical_10_18_7_reproduced=True,seconds=time.monotonic()-start,
        network_attempts=e.network_attempts,original_files_changed=False))
    print(result.query("scope=='old20_to_new8'").to_string(index=False),flush=True)


if __name__=='__main__':main()
