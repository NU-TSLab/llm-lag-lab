"""Bounded VAD exploration, participant-disjoint evaluation, full nested setting selection.

Original audio/text/models are read only; all outputs stay beside this script.
"""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='1'
import sys,json,time,itertools,argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import librosa
from sklearn.metrics import confusion_matrix,f1_score
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261022/evidence_based_improvement'))
import compare as b
m=b.m;F=b.AUDIO
SHIFTS=[-6,-4,-3,-2,-1,0,1,2,3,4,6]
GAPS=[.10,.15,.20,.25,.35,.50]
MINIMUMS=[.06,.10,.14]
GRID=[dict(setting=f's{i:03d}',shift_db=s,gap_seconds=g,min_speech_seconds=n)
      for i,(s,g,n) in enumerate(itertools.product(SHIFTS,GAPS,MINIMUMS))]

def extract_one(path):
    y,_=librosa.load(path,sr=16000,mono=True)
    db=20*np.log10(librosa.feature.rms(y=y,frame_length=512,hop_length=160,center=True)[0]+1e-10)
    threshold=max(np.percentile(db,10)+.35*(np.percentile(db,90)-np.percentile(db,10)),db.max()-30)
    out=[]
    for cfg in GRID:
        mask=db>threshold+cfg['shift_db']
        for s,e in m.spans(mask):
            if e-s<round(cfg['min_speech_seconds']/.01):mask[s:e]=False
        for s,e in m.spans(~mask):
            if s>0 and e<len(mask) and e-s<round(cfg['gap_seconds']/.01):mask[s:e]=True
        runs=m.spans(mask)
        if not runs:
            out.append(dict(**cfg,valid=False));continue
        first,last=runs[0][0],runs[-1][1]
        gaps=np.array([(e-s)*.01 for s,e in m.spans(~mask) if s>first and e<last])
        lengths=np.array([(e-s)*.01 for s,e in runs]);span=(last-first)*.01
        out.append(dict(**cfg,valid=True,response_onset_latency_seconds=first*.01,
                        continuous_speech_mean_seconds=float(lengths.mean()),internal_speech_ratio=1-gaps.sum()/span,
                        threshold_db=float(threshold+cfg['shift_db']),duration=len(y)/16000,
                        activity_seconds=float(lengths.sum()),run_count=len(runs)))
    return path,out

def transformed(d,tr,te):
    a=d[F].to_numpy();n=d[['normal_'+f for f in F]].to_numpy()
    floors=np.maximum(np.median(abs(n[tr]),axis=0)*.1,.001)
    x=(a-n)/(abs(n)+floors);qs=d.question_id.to_numpy()
    for q in np.unique(qs):x[qs==q]-=np.median(x[tr[qs[tr]==q]],axis=0)
    return x[tr],x[te]

def predict(d,tr,te,mode):
    x,z=transformed(d,tr,te)
    if mode=='fusion':
        t=d[b.TEXT].to_numpy();x=np.c_[t[tr],x];z=np.c_[t[te],z]
    clf=m.classifier().fit(x,d.true_label.to_numpy()[tr])
    prob=m.probabilities(clf,z);ids=d.participant_id.to_numpy()[te]
    return {pid:m.aggregate(prob[ids==pid]) for pid in np.unique(ids)}

def worker(setting):
    dest=OUT/'condition_cache'/f'{setting}.json'
    if dest.exists():return json.loads(dest.read_text())
    d=pd.read_csv(OUT/'features.csv');d=d[d.setting==setting].reset_index(drop=True)
    ids=sorted(d.participant_id.unique());old=sorted(d.loc[d.cohort=='old20','participant_id'].unique())
    y=d.groupby('participant_id').true_label.first().to_dict();who=d.participant_id.to_numpy()
    output=[]
    for ev,pop in [('old20_LOPO',old),('all28_LOPO',ids),('old20_to_new8',ids)]:
        for hold in (pop if ev!='old20_to_new8' else ['new8']):
            tr=np.flatnonzero(np.isin(who,pop)&(who!=hold)) if hold!='new8' else np.flatnonzero(np.isin(who,old))
            te=np.flatnonzero(who==hold) if hold!='new8' else np.flatnonzero(~np.isin(who,old))
            assert not set(who[tr])&set(who[te])
            for mode in ['audio','fusion']:
                probs=predict(d,tr,te,mode)
                for p,prob in probs.items():
                    output.append(dict(setting=setting,evaluation=ev,mode=mode,participant_id=p,
                                       truth=y[p],predicted=m.LABELS[prob.argmax()],prob=prob.tolist()))
    obj=dict(setting=setting,predictions=output)
    dest.write_text(json.dumps(obj,ensure_ascii=False));return obj

def nested_worker(setting):
    dest=OUT/'nested_cache'/f'{setting}.npz'
    if dest.exists():return setting
    d=pd.read_csv(OUT/'features.csv');d=d[d.setting==setting].reset_index(drop=True)
    who=d.participant_id.to_numpy();ids=sorted(set(who));old=sorted(d.loc[d.cohort=='old20','participant_id'].unique())
    results={}
    # A pair-excluded fit is shared by the two outer/inner directions, with no heldout data in preprocessing.
    for name,pop in [('old20',old),('all28',ids)]:
        probs=np.full((len(pop),len(pop),3),np.nan)
        for i,j in itertools.combinations(range(len(pop)),2):
            tr=np.flatnonzero(np.isin(who,pop)&~np.isin(who,[pop[i],pop[j]]))
            te=np.flatnonzero(np.isin(who,[pop[i],pop[j]]))
            pred=predict(d,tr,te,'fusion')
            probs[i,j]=pred[pop[j]];probs[j,i]=pred[pop[i]]
        results[name]=probs
    np.savez_compressed(dest,**results);return setting

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['extract','evaluate','nested'],required=True);ap.add_argument('--workers',type=int,default=2);args=ap.parse_args()
    start=time.time();OUT.mkdir(exist_ok=True)
    for dirname in ['condition_cache','nested_cache']: (OUT/dirname).mkdir(exist_ok=True)
    if args.stage=='extract':
        d=b.dataset();ids=json.loads((ROOT/'20261022/onset_fluency_validation/private/id_map.json').read_text())
        manifest=pd.read_csv(ROOT/'20261022/onset_fluency_validation/private/source_manifest.csv');manifest.participant_id=manifest.participant_id.map(ids)
        paths=sorted(set(manifest.answer_audio)|set(manifest.normal_audio));raw={}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i,(path,r) in enumerate(pool.map(extract_one,paths),1):
                raw[path]=r
                if i%20==0:print('EXTRACT',i,len(paths),flush=True)
        quality=pd.DataFrame([dict(path=path,role='baseline' if path in set(manifest.normal_audio) else 'answer',**r) for path,rr in raw.items() for r in rr])
        quality.to_csv(OUT/'recording_features.csv',index=False,encoding='utf-8-sig')
        rec=[];invalid=[]
        for cfg in GRID:
            if any(not raw[p][int(cfg['setting'][1:])]['valid'] for p in paths):invalid.append(cfg);continue
            g=d.copy();g['setting']=cfg['setting']
            for row in manifest.itertuples():
                mask=g.participant_id.eq(row.participant_id)&g.question_id.eq(row.question_id)
                for role,path in [('',row.answer_audio),('normal_',row.normal_audio)]:
                    vals=raw[path][int(cfg['setting'][1:])]
                    for f in F:g.loc[mask,role+f]=vals[f]
            rec.append(g)
        features=pd.concat(rec,ignore_index=True);features.to_csv(OUT/'features.csv',index=False,encoding='utf-8-sig')
        ref=next(c for c in GRID if c['shift_db']==0 and c['gap_seconds']==.15 and c['min_speech_seconds']==.10)
        base=features[features.setting==ref['setting']].sort_values(['participant_id','question_id'])
        orig=d.sort_values(['participant_id','question_id']);error=np.max(abs(base[F].to_numpy()-orig[F].to_numpy()))
        assert error<1e-8,error
        # Verify numerical optimized preprocessing against the original implementation.
        tr=np.flatnonzero(base.cohort.eq('old20'));te=np.flatnonzero(base.cohort.eq('new8'))
        x,z=transformed(base,tr,te);a,c=b.transform(base.iloc[tr],base.iloc[te],F)
        assert np.allclose(x,a) and np.allclose(z,c)
        protocol=dict(grid=GRID,invalid_settings=invalid,reference=ref,base_max_error=float(error),participants=28,answers=168,recordings=len(paths),
          rank_rule='Accuracy, then Macro-F1, then nearest original parameters; no labels changed/exclusions',
          scope='Audio3 and fusion5 fixed. L2 LR C=.1 balanced, train-only baseline relative difference/question medians/impute/RobustScaler, confidence aggregation.',
          threshold='max(p10+.35*(p90-p10), max-30)+shift_db; relative digital RMS dB, not calibrated sound-pressure dB',
          caveat='All cohorts previously explored. Per-condition LOPO separates fitting, not setting selection. Best scores are exploratory. Nested selects from all valid settings inside training subjects only.')
        (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    else:
        settings=pd.read_csv(OUT/'features.csv',usecols=['setting']).setting.unique().tolist()
        records=[]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i,result in enumerate(pool.map(worker if args.stage=='evaluate' else nested_worker,settings),1):
                if args.stage=='evaluate':records.extend(result['predictions'])
                print(args.stage,i,'/',len(settings),'elapsed',round(time.time()-start),flush=True)
        if args.stage=='evaluate':
            p=pd.DataFrame(records);p.to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig');metrics=[]
            for (s,ev,mode),g in p.groupby(['setting','evaluation','mode']):
                cm=confusion_matrix(g.truth,g.predicted,labels=m.LABELS)
                metrics.append(dict(setting=s,evaluation=ev,mode=mode,n=len(g),correct=int(np.trace(cm)),accuracy=np.trace(cm)/len(g),macro_f1=f1_score(g.truth,g.predicted,labels=m.LABELS,average='macro',zero_division=0),middle_recall=cm[1,1]/max(1,cm[1].sum()),cm=json.dumps(cm.tolist())))
            pd.DataFrame(metrics).merge(pd.DataFrame(GRID),on='setting').to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
    print('DONE',args.stage,'seconds',time.time()-start,flush=True)

if __name__=='__main__':main()
