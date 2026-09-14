#!/usr/bin/env python3
"""120回答の波形拡張→包括特徴再抽出→漏洩防止Nested LOPO評価。

研究音声は外部送信しない。加工WAVは一時ファイルだけで、保存するのは特徴CSVと評価結果。
"""
from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import argparse,json,re,sys,warnings,time
import numpy as np
import pandas as pd
import librosa,soundfile as sf
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix

ROOT=Path('/home/ts-lab/LLM/LLM_Main');SRC=ROOT/'audio_inputs'
OUT=ROOT/'20260914'/'comprehensive_audio_augmentation_validation';CACHE=OUT/'augmented_comprehensive_features_1200.csv'
sys.path[:0]=[str(ROOT/'20260825'),str(ROOT/'20260911')]
from evaluate_artificial_audio_augmentation import augment,VARIANTS,POLICIES,SR
import extract_ascoe_comprehensive_features as base
import extract_ascoe_supplemental_features as extra
from analyze_audio_inputs_features import NamePattern

LABELS=np.array(['低','中','高']); YMAP={x:i for i,x in enumerate(LABELS)}
TEXT=['sentence_score','vocabulary_score'];KS=(1,2,3,5,7,10);CS=(.03,.1,.3,1.0)
EXACT={'question_number','sample_rate_analysis','transcript_characters','speech_threshold_rms','dc_offset'}
BAD=('transcript_','hnr_autocorrelation_','formant_f1_','formant_f2_','formant_f3_')

def clock(seconds):
    if seconds is None or not np.isfinite(seconds):return '--:--:--'
    seconds=max(0,int(seconds));return f'{seconds//3600:02d}:{seconds%3600//60:02d}:{seconds%60:02d}'

class Progress:
    def __init__(self,label,total):self.label=label;self.total=total;self.start=time.monotonic()
    def show(self,done,detail=''):
        elapsed=time.monotonic()-self.start;eta=elapsed/done*(self.total-done) if done else None
        print(f'[{self.label}] {done}/{self.total} ({done/self.total:6.2%}) '
              f'elapsed={clock(elapsed)} eta={clock(eta)} {detail}',flush=True)

def extract_augmented(job):
    source,variant=map(str,job);p=Path(source);m=re.fullmatch(r'(.+)_q([1-6])',p.stem)
    if not m:raise ValueError(p.name)
    y,_=librosa.load(p,sr=SR,mono=True);z=augment(y,p.name,variant)
    with TemporaryDirectory(prefix='understanding_aug_') as td:
        q=Path(td)/(p.stem+'.wav');sf.write(q,z,SR);q.with_suffix('.txt').write_text('',encoding='utf-8')
        base.PAT=NamePattern(m.group(1),'answer',int(m.group(2)))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');row=base.extract(q);sup=extra.extract(q)
    sup.pop('response_id',None);sup['jitter_frame_period_proxy']=sup.pop('jitter_local',np.nan);row.update(sup)
    row.update(audio_file=p.name,participant_id=m.group(1),question_number=int(m.group(2)),variant=variant)
    for c in list(row):
        if c.startswith('transcript_'):row.pop(c,None)
    return row

def extract_all(workers):
    files=sorted(SRC.glob('*_q[1-6].wav'));assert len(files)==120,f'expected 120 WAV, got {len(files)}'
    jobs=[(str(p),v) for p in files for v in VARIANTS];rows=[];errors=[]
    print(f'[stage 1/2] feature extraction: {len(files)} WAV x {len(VARIANTS)} variants = {len(jobs)} rows; workers={workers}',flush=True)
    progress=Progress('extract',len(jobs))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fs={ex.submit(extract_augmented,j):j for j in jobs}
        for i,f in enumerate(as_completed(fs),1):
            try:rows.append(f.result())
            except Exception as z:errors.append({'audio_file':Path(fs[f][0]).name,'variant':fs[f][1],'error':repr(z)})
            if i==1 or i%10==0 or i==len(jobs):progress.show(i,f'errors={len(errors)} last={Path(fs[f][0]).name}:{fs[f][1]}')
    if errors:(OUT/'extraction_errors.json').write_text(json.dumps(errors,ensure_ascii=False,indent=2));raise RuntimeError(f'{len(errors)} extraction errors')
    d=pd.DataFrame(rows).sort_values(['participant_id','question_number','variant']);d.to_csv(CACHE,index=False,encoding='utf-8-sig')
    (OUT/'extraction_manifest.json').write_text(json.dumps({'source_wav':120,'variants':VARIANTS,'rows':len(d),'wav_saved':False,'local_only':True},ensure_ascii=False,indent=2));return d

def metric(y,p):return {'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y,p,labels=[0,1,2]).tolist()}
def fit_transform(train,test,y,k):
    im=SimpleImputer(strategy='median');a=im.fit_transform(train);b=im.transform(test);var=np.var(a,axis=0)>1e-12;a=a[:,var];b=b[:,var];names=np.asarray(train.columns)[var]
    with warnings.catch_warnings():warnings.simplefilter('ignore');s=f_classif(a,y)[0]
    ix=np.argsort(-np.nan_to_num(s,nan=-np.inf),kind='stable')[:min(k,len(s))];sc=RobustScaler();return sc.fit_transform(a[:,ix]),sc.transform(b[:,ix]),names[ix].tolist()
def clf(c):return LogisticRegression(C=c,class_weight='balanced',solver='lbfgs',max_iter=4000,random_state=0)
def build_views(raw):
    nums=[c for c in raw.select_dtypes(include=np.number) if c not in EXACT and not any(x in c for x in BAD)]
    g=raw.groupby(['participant_id','variant'])[nums].median().reset_index();return g,nums
def rows_for(g,text,participants,policy,features):
    q=g[g.participant_id.isin(participants)&g.variant.isin(POLICIES[policy])].merge(text,on='participant_id');return q, q[TEXT+features],q.label.map(YMAP).to_numpy()
def predict_one(g,text,train_ids,test_id,policy,k,c,features,mode):
    tr,x,y=rows_for(g,text,train_ids,policy,features);te=g[(g.participant_id==test_id)&(g.variant=='original')].merge(text,on='participant_id')
    aa,ab,n=fit_transform(tr[features],te[features],y,k)
    if mode=='audio':a,b=aa,ab
    else:
        # Keep the two established text variables; select only the audio branch.
        im=SimpleImputer(strategy='median');ta=im.fit_transform(tr[TEXT]);tb=im.transform(te[TEXT]);sc=RobustScaler();ta=sc.fit_transform(ta);tb=sc.transform(tb);a=np.c_[ta,aa];b=np.c_[tb,ab]
    m=clf(c).fit(a,y);return int(m.predict(b)[0]),n
def inner_select(g,text,train_ids,policies,features,mode,status_prefix=''):
    best=None
    total=len(policies)*len(KS)*len(CS);done=0;started=time.monotonic()
    for policy_no,policy in enumerate(policies,1):
      for k_no,k in enumerate(KS,1):
       print(f'{status_prefix} inner policy={policy} ({policy_no}/{len(policies)}) k={k} ({k_no}/{len(KS)})',flush=True)
       for c in CS:
        yy=[];pp=[]
        for v in train_ids:
            p,_=predict_one(g,text,[x for x in train_ids if x!=v],v,policy,k,c,features,mode);pp.append(p);yy.append(int(text.set_index('participant_id').loc[v].label_code))
        m=metric(yy,pp);key=(m['macro_f1'],m['accuracy'],policy=='none',-k,-abs(np.log10(c)+1))
        if best is None or key>best[0]:best=(key,policy,k,c,m)
        done+=1
       elapsed=time.monotonic()-started;eta=elapsed/done*(total-done) if done else None
       print(f'{status_prefix} inner {done}/{total} ({done/total:.1%}) elapsed={clock(elapsed)} eta={clock(eta)}',flush=True)
    return best[1:]
def nested(g,text,policies,features,mode,name):
    ids=text.participant_id.tolist();rows=[];progress=Progress(f'evaluate:{name}',len(ids))
    for i,test in enumerate(ids,1):
        print(f'[outer] method={name} participant={test} fold={i}/{len(ids)}: selecting only with other participants',flush=True)
        train=[x for x in ids if x!=test];policy,k,c,im=inner_select(g,text,train,policies,features,mode,f'  [{i}/{len(ids)} {test}]');p,n=predict_one(g,text,train,test,policy,k,c,features,mode)
        true=int(text.set_index('participant_id').loc[test].label_code);rows.append({'method':name,'participant_id':test,'true_label':LABELS[true],'predicted_label':LABELS[p],'correct':true==p,'policy':policy,'k':k,'C':c,'selected_features':';'.join(n),'inner_macro_f1':im['macro_f1']});progress.show(i,f'last={test} selected={policy},k={k},C={c}')
    return rows
def evaluate(raw):
    print(f'[stage 2/2] nested LOPO evaluation: loaded feature rows={len(raw)}',flush=True)
    g,features=build_views(raw);score=pd.read_csv(ROOT/'score.csv',encoding='cp932').rename(columns={'参加者ID':'participant_id','クラスタ':'label'})
    text=pd.read_csv(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv',encoding='utf-8-sig')[['participant_id']+TEXT];text=score[['participant_id','label']].merge(text,on='participant_id');text['label_code']=text.label.map(YMAP)
    specs=[(('none',),'audio','音声・増量なし'),(('none','safe','full'),'audio','音声・増量方針を内側選択'),(('none',),'fusion','テキスト＋音声・増量なし'),(('none','safe','full'),'fusion','テキスト＋音声・増量方針を内側選択')]
    allrows=[];summary=[]
    for policies,mode,name in specs:
        print(f'[method start] {name} policies={policies} mode={mode}',flush=True)
        r=nested(g,text,policies,features,mode,name);allrows+=r;m=metric([YMAP[x['true_label']] for x in r],[YMAP[x['predicted_label']] for x in r]);summary.append({'method':name,**m,'policy_counts':dict(Counter(x['policy'] for x in r))})
        print(f'[method complete] {name} accuracy={m["accuracy"]:.3f} macro_f1={m["macro_f1"]:.3f}',flush=True)
    pd.DataFrame(allrows).to_csv(OUT/'nested_lopo_predictions.csv',index=False,encoding='utf-8-sig');pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig')
    (OUT/'results.json').write_text(json.dumps({'protocol':'outer participant LOPO; inner participant LOPO selects augmentation policy, k and C; held participant original and all derivatives excluded from training','independent_participants':20,'derived_rows':len(raw),'feature_candidates':len(features),'results':summary},ensure_ascii=False,indent=2));print(pd.DataFrame(summary).to_string(index=False))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['extract','evaluate','all'],default='all');ap.add_argument('--workers',type=int,default=2);ap.add_argument('--force-extract',action='store_true');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    print(f'[start] stage={a.stage} output={OUT}',flush=True);raw=None
    if a.stage in ('extract','all'):raw=extract_all(a.workers) if a.force_extract or not CACHE.exists() else pd.read_csv(CACHE)
    if a.stage in ('evaluate','all'):
        if raw is None:
            if not CACHE.exists():raise FileNotFoundError(f'run --stage extract first: {CACHE}')
            raw=pd.read_csv(CACHE)
        evaluate(raw)
    print('[complete] all requested processing finished',flush=True)
if __name__=='__main__':main()
