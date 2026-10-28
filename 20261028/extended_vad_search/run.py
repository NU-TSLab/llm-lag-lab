"""Finite, logged, local-only exploratory VAD search. Never changes originals.

Scope: energy VAD parameters, fixed LR C=.1 and fixed three audio features.
Selection is post-hoc, not an independent accuracy estimate.
"""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='1'
import sys,json,time,itertools,hashlib,sqlite3,platform,argparse,signal
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import numpy as np
import pandas as pd
import librosa
import sklearn
from sklearn.metrics import confusion_matrix,f1_score
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261022/evidence_based_improvement'));import compare as b
m=b.m;F=b.AUDIO
PARAMS=['alpha','cap_db','shift_db','gap_seconds','min_speech_seconds']
EVALS=['old20_LOPO','all28_LOPO','old20_to_new8'];MODES=['audio','fusion']
G={}
def key(c):return '|'.join(format(float(c[k]),'.8g') for k in PARAMS)
def grid():
    candidates={}
    def add(alpha,cap,shift,gap,minimum,stage):
        c=dict(zip(PARAMS,map(float,[alpha,cap,shift,gap,minimum])));c['stage']=stage
        candidates.setdefault(key(c),c)
    gaps=sorted(set([round(.08+.02*i,2) for i in range(22)]+[.15,.25,.35]))
    for shift,gap,minimum in itertools.product(np.arange(-4,2.001,.125),gaps,np.arange(.04,.1601,.01)):
        add(.35,30,round(shift,3),gap,round(minimum,2),'dense')
    for a,cap,s,g,n in itertools.product([.2,.275,.35,.425,.5],[20,25,30,35,40],[-4,-3,-2,-1,0,1,2],[.1,.15,.2,.25,.35,.5],[.06,.08,.10,.12,.14]):
        add(a,cap,s,g,n,'adaptive_rule')
    previous=pd.read_csv(ROOT/'20261028/vad_parameter_search/combined_metrics.csv').drop_duplicates('key')
    for r in previous.itertuples():add(.35,30,r.shift_db,r.gap_seconds,r.min_speech_seconds,'previous_replay')
    # Fixed seeded permutation prevents time order being tied to one side of parameter range.
    result=list(candidates.values());order=np.random.default_rng(20261028).permutation(len(result))
    return [dict(setting=f'e{i:05d}',**result[j]) for i,j in enumerate(order)]

def prepare():
    OUT.mkdir(exist_ok=True);d=b.dataset().reset_index(drop=True);d.to_csv(OUT/'input_snapshot.csv',index=False,encoding='utf-8-sig')
    src=ROOT/'20261022/onset_fluency_validation/private/source_manifest.csv'
    manifest=pd.read_csv(src);ids=json.loads((src.parent/'id_map.json').read_text());manifest.participant_id=manifest.participant_id.map(ids)
    lookup=manifest.set_index(['participant_id','question_id']);paths=sorted(set(manifest.answer_audio)|set(manifest.normal_audio))
    frames={};qc=[]
    for i,path in enumerate(paths):
        y,_=librosa.load(path,sr=16000,mono=True)
        if not np.isfinite(y).all() or len(y)<512:raise ValueError(path)
        db=20*np.log10(librosa.feature.rms(y=y,frame_length=512,hop_length=160,center=True)[0]+1e-10)
        frames[f'r{i}']=db
        qc.append(dict(recording=i,path=path,sha256=m.sha256(Path(path)),duration=len(y)/16000,p10=float(np.percentile(db,10)),p90=float(np.percentile(db,90)),peak=float(db.max())))
    np.savez_compressed(OUT/'energy_cache.npz',**frames)
    pd.DataFrame(qc).to_csv(OUT/'source_hashes_private.csv',index=False,encoding='utf-8-sig')
    index={p:i for i,p in enumerate(paths)}
    mapping=[dict(participant_id=r.participant_id,question_id=r.question_id,answer=index[lookup.loc[(r.participant_id,r.question_id)].answer_audio],baseline=index[lookup.loc[(r.participant_id,r.question_id)].normal_audio]) for r in d.itertuples()]
    pd.DataFrame(mapping).to_csv(OUT/'recording_map.csv',index=False)
    configs=grid();pd.DataFrame(configs).to_csv(OUT/'search_grid.csv',index=False)
    spec=dict(start_utc=datetime.now(timezone.utc).isoformat(),grid_count=len(configs),parameters=PARAMS,
      dense='alpha=.35 cap=30; shift -4..2 by .125 dB; gaps .08.. .50 by .02 plus .15,.25,.35; minimum .04.. .16 by .01 s',
      adaptive='alpha .2,.275,.35,.425,.5; cap20,25,30,35,40; shift -4..2 by1; gap .1,.15,.2,.25,.35,.5; minimum .06,.08,.1,.12,.14',
      rank='all28 fusion correct count, macroF1, middle recall, nearest original params, parameter key',
      model='Fixed LR C=.1 balanced L2, original 3 audio and 2 text features. Training-only speaker baseline floors, question medians, median imputation, RobustScaler. Confidence weighted six-answer aggregation.',
      excluded='No participant removal, no relabeling, no per-person/question VAD setting, no test fitted preprocessing.',
      validity='A setting is invalid if any of the196 recordings has no activity after duration filtering. This label-free whole-corpus QC is not an independent heldout test.',
      selection='Every maximum is exploratory; all28 final labels used for ranking. New8 previously explored. Cannot establish globally optimal continuous params or verified speech segmentation.',
      versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,librosa=librosa.__version__,sklearn=sklearn.__version__),
      source_sha256={str(p.relative_to(ROOT)):m.sha256(p) for p in [src,ROOT/'20261019/comprehension_models/model_utils.py',ROOT/'20261022/evidence_based_improvement/compare.py',OUT/'input_snapshot.csv',OUT/'search_grid.csv',Path(__file__)]})
    (OUT/'protocol.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2))
    print('PREPARED',len(configs),'settings',flush=True)

def init():
    d=pd.read_csv(OUT/'input_snapshot.csv');mp=pd.read_csv(OUT/'recording_map.csv');qc=pd.read_csv(OUT/'source_hashes_private.csv');cache=np.load(OUT/'energy_cache.npz')
    who=d.participant_id.to_numpy();ids=sorted(set(who));old=sorted(d.loc[d.cohort=='old20','participant_id'].unique())
    person={p:i for i,p in enumerate(ids)};pidx=np.array([person[p] for p in who]);yt=d.groupby('participant_id').true_label.first().reindex(ids).to_numpy()
    folds=[];ev_ids={}
    for ev,pop in [('old20_LOPO',old),('all28_LOPO',ids),('old20_to_new8',ids)]:
        ev_ids[ev]=old if ev=='old20_LOPO' else ids if ev=='all28_LOPO' else sorted(set(ids)-set(old))
        for pid in pop if ev!='old20_to_new8' else ['new8']:
            tr=np.flatnonzero(np.isin(who,pop)&(who!=pid)) if pid!='new8' else np.flatnonzero(np.isin(who,old))
            te=np.flatnonzero(who==pid) if pid!='new8' else np.flatnonzero(~np.isin(who,old))
            assert not set(who[tr])&set(who[te])
            groups=[(person[p],np.flatnonzero(who[te]==p)) for p in sorted(set(who[te]))]
            folds.append((ev,tr,te,groups))
    db_values=[cache[f'r{i}'] for i in range(len(qc))]
    # Do not round-trip quantiles through CSV: a 1-ULP threshold difference can flip an equality frame.
    G.update(d=d,db=db_values,qlo=np.array([np.percentile(z,10) for z in db_values]),qhi=np.array([np.percentile(z,90) for z in db_values]),peaks=np.array([z.max() for z in db_values]),
             aidx=mp.answer.to_numpy(),nidx=mp.baseline.to_numpy(),who=who,ids=ids,old=old,person=person,yt=yt,
             y=d.true_label.to_numpy(),q=d.question_id.to_numpy(),text=d[b.TEXT].to_numpy(float),folds=folds,ev_ids=ev_ids)

def features(c):
    values=[];qc=[]
    for i,db in enumerate(G['db']):
        threshold=max(G['qlo'][i]+c['alpha']*(G['qhi'][i]-G['qlo'][i]),G['peaks'][i]-c['cap_db'])+c['shift_db']
        mask=db>threshold
        for s,e in m.spans(mask):
            if e-s<round(c['min_speech_seconds']/.01):mask[s:e]=False
        for s,e in m.spans(~mask):
            if s>0 and e<len(mask) and e-s<round(c['gap_seconds']/.01):mask[s:e]=True
        runs=m.spans(mask)
        if not runs:return None,dict(invalid_recording=i)
        first,last=runs[0][0],runs[-1][1];gaps=np.array([(e-s)*.01 for s,e in m.spans(~mask) if s>first and e<last]);lengths=np.array([(e-s)*.01 for s,e in runs])
        ratio=1-gaps.sum()/((last-first)*.01)
        values.append([first*.01,float(lengths.mean()),float(ratio)])
        qc.append([threshold,len(runs),ratio,float(lengths.sum())])
    qc=np.asarray(qc);return np.asarray(values),dict(invalid_recording=-1,near_all_speech=int((qc[:,2]>.99).sum()),median_runs=float(np.median(qc[:,1])),threshold_min=float(qc[:,0].min()),threshold_max=float(qc[:,0].max()))

def prep(v,tr):
    x=v[G['aidx']];n=v[G['nidx']]
    floors=np.maximum(np.median(abs(n[tr]),axis=0)*.1,.001);x=(x-n)/(abs(n)+floors)
    for q in np.unique(G['q']):x[G['q']==q]-=np.median(x[tr[G['q'][tr]==q]],axis=0)
    return x

def evaluate(c):
    begin=time.monotonic();v,qc=features(c)
    if v is None:return dict(config=c,valid=False,qc=qc,seconds=time.monotonic()-begin)
    results={ev:{mode:np.full((len(G['ids']),3),np.nan) for mode in MODES} for ev in EVALS}
    for ev,tr,te,groups in G['folds']:
        x=prep(v,tr)
        for mode in MODES:
            allx=x if mode=='audio' else np.c_[G['text'],x]
            clf=m.classifier().fit(allx[tr],G['y'][tr]);prob=m.probabilities(clf,allx[te])
            for pi,ix in groups:results[ev][mode][pi]=m.aggregate(prob[ix])
    summary=[];predictions={}
    for ev in EVALS:
        select=[G['person'][p] for p in G['ev_ids'][ev]];y=G['yt'][select]
        predictions[ev]={}
        for mode in MODES:
            probs=results[ev][mode][select];pred=m.LABELS[probs.argmax(1)];cm=confusion_matrix(y,pred,labels=m.LABELS)
            summary.append(dict(evaluation=ev,mode=mode,n=len(y),correct=int(np.trace(cm)),accuracy=float(np.trace(cm)/len(y)),macro_f1=float(f1_score(y,pred,labels=m.LABELS,average='macro',zero_division=0)),middle_recall=float(cm[1,1]/max(1,cm[1].sum())),cm=cm.tolist()))
            predictions[ev][mode]=dict(ids=G['ev_ids'][ev],truth=y.tolist(),predicted=pred.tolist(),probabilities=probs.tolist())
    return dict(config=c,valid=True,qc=qc,summary=summary,predictions=predictions,features_sha256=hashlib.sha256(v.tobytes()).hexdigest(),seconds=time.monotonic()-begin)

def run(workers,max_seconds=None,max_conditions=None):
    """Resume only uncommitted configurations; Ctrl+C finishes a small bounded queue."""
    if workers<1 or (max_seconds is not None and max_seconds<=0) or (max_conditions is not None and max_conditions<0):raise ValueError('Invalid worker/time/count limit')
    if (OUT/'STOP_REQUESTED').exists():raise RuntimeError('STOP_REQUESTED exists; remove it intentionally before restarting')
    import fcntl
    lock=open(OUT/'search.lock','a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another search process is already running')
    (OUT/'sessions').mkdir(exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    record=dict(start_utc=datetime.now(timezone.utc).isoformat(),script_sha256=m.sha256(Path(__file__)),workers=workers,max_seconds=max_seconds,max_conditions=max_conditions)
    (OUT/'sessions'/f'{stamp}.json').write_text(json.dumps(record,indent=2))
    configs=pd.read_csv(OUT/'search_grid.csv').to_dict('records');con=sqlite3.connect(OUT/'results.sqlite3');con.execute('CREATE TABLE IF NOT EXISTS results (setting TEXT PRIMARY KEY, valid INTEGER NOT NULL, payload TEXT NOT NULL)')
    done={r[0] for r in con.execute('SELECT setting FROM results')};todo=[c for c in configs if c['setting'] not in done]
    if max_conditions is not None:todo=todo[:max_conditions]
    start=time.monotonic();last=start;i=0;best=0;valid=0;last_setting=None;stopping=False
    for (blob,) in con.execute('SELECT payload FROM results WHERE valid=1'):
        rr=json.loads(blob);best=max(best,next(z['correct'] for z in rr['summary'] if z['evaluation']=='all28_LOPO' and z['mode']=='fusion'))
    def request_stop(signum,frame):
        nonlocal stopping
        stopping=True
    previous={s:signal.signal(s,request_stop) for s in [signal.SIGINT,signal.SIGTERM]}
    print('RESUME remaining',len(configs)-len(done),'scheduled',len(todo),'workers',workers,flush=True)
    def save_progress(final=False):
        con.commit();completed=con.execute('SELECT COUNT(*) FROM results').fetchone()[0]
        status=dict(stage=('complete' if completed==len(configs) else 'paused') if final else 'search',completed=completed,total=len(configs),remaining=len(configs)-completed,valid_in_session=valid,best_all28_fusion=best,elapsed_session_seconds=round(time.monotonic()-start),last_setting=last_setting,updated_utc=datetime.now(timezone.utc).isoformat())
        (OUT/'progress.json').write_text(json.dumps(status,ensure_ascii=False,indent=2));print(json.dumps(status,ensure_ascii=False),flush=True)
        return status
    try:
        # At most 2*workers submitted jobs: stopping drains only a few conditions, not the whole grid.
        iterator=iter(todo)
        with ProcessPoolExecutor(max_workers=workers,initializer=init) as pool:
            pending=set()
            def submit_one():
                try:c=next(iterator)
                except StopIteration:return False
                pending.add(pool.submit(evaluate,c));return True
            for _ in range(workers*2):
                if not submit_one():break
            while pending:
                if max_seconds is not None and time.monotonic()-start>=max_seconds:stopping=True
                if (OUT/'STOP_REQUESTED').exists():stopping=True
                completed,_=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
                for future in completed:
                    pending.remove(future);res=future.result();i+=1;last_setting=res['config']['setting']
                    con.execute('INSERT INTO results VALUES (?,?,?)',(last_setting,int(res['valid']),json.dumps(res,ensure_ascii=False)))
                    if res['valid']:
                        valid+=1;best=max(best,next(z['correct'] for z in res['summary'] if z['evaluation']=='all28_LOPO' and z['mode']=='fusion'))
                    if i%20==0:con.commit()
                    if max_seconds is not None and time.monotonic()-start>=max_seconds:stopping=True
                    if not stopping:submit_one()
                if time.monotonic()-last>=30:save_progress();last=time.monotonic()
        status=save_progress(final=True);record.update(end_utc=datetime.now(timezone.utc).isoformat(),active_seconds=time.monotonic()-start,newly_committed=i,remaining_after=status['remaining'])
        (OUT/'sessions'/f'{stamp}.json').write_text(json.dumps(record,indent=2))
        if status['remaining']==0:(OUT/'search_completed.json').write_text(json.dumps(dict(completed_utc=record['end_utc'],elapsed_session_seconds=record['active_seconds'],settings=len(configs),remaining_after=0),indent=2))
    finally:
        con.commit();con.close()
        for s,handler in previous.items():signal.signal(s,handler)
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()

def selftest():
    init();c=dict(alpha=.35,cap_db=30.,shift_db=0.,gap_seconds=.15,min_speech_seconds=.1,setting='test',stage='test')
    v,q=features(c);d=G['d'];assert v is not None
    assert np.allclose(v[G['aidx']],d[F].to_numpy(),atol=1e-8)
    assert np.allclose(v[G['nidx']],d[['normal_'+f for f in F]].to_numpy(),atol=1e-8)
    tr=np.flatnonzero(d.cohort.eq('old20'));te=np.flatnonzero(d.cohort.eq('new8'));x=prep(v,tr);a,z=b.transform(d.iloc[tr],d.iloc[te],F);assert np.allclose(x[tr],a) and np.allclose(x[te],z)
    r=evaluate(c);prior=pd.read_csv(ROOT/'20261028/measurement_benefit/metrics.csv');prior=prior[prior.condition.eq('gap_0.15')]
    for row in r['summary']:
        pp=prior[(prior.evaluation==row['evaluation'])&(prior['mode']==row['mode'])].iloc[0]
        assert row['correct']==int(pp.correct),(row,pp)
    (OUT/'selftest.json').write_text(json.dumps(dict(base_feature_max_error=float(np.max(abs(v[G['aidx']]-d[F].to_numpy()))),metrics=r['summary']),ensure_ascii=False,indent=2))
    print('SELFTEST PASSED',r['seconds'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','selftest','run']);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--max-minutes',type=float);ap.add_argument('--max-conditions',type=int);args=ap.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='selftest':selftest()
    else:run(args.workers,max_seconds=args.max_minutes*60 if args.max_minutes is not None else None,max_conditions=args.max_conditions)
