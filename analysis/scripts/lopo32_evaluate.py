"""Score-only three-class labels and participant LOPO for 28 legacy + 4 new recordings."""
import argparse
import ast
from itertools import combinations
import json
import os
from pathlib import Path
import warnings

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'

import numpy as np
import openpyxl
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from lopo32_new_features import CORE, OUT, PEOPLE, ROOT, TEXT, load, sha, source_rows

LABEL=np.array(['低','中','高']); PROB=['p_low','p_mid','p_high']
SCORES={'uniform':'均一4点','inverse':'正答率の逆数配点','linear':'不正解率で加点','discr':'難易度＋識別力（補足）'}
BOUNDS={'natural':'得点のまとまり','tertile':'三分位','fixed':'従来境界'}
MODES={'text':'テキストのみ','audio':'音声のみ','early':'特徴量統合','late':'確率融合50:50'}
SCOPES={'strict32':'32名LOPO・境界／配点は学習31名','global32':'32名LOPO・全32名でラベルを先に固定（参考）',
        'fixed32':'32名LOPO・従来境界','legacy28':'従来28名LOPO・従来境界'}
SOURCE=ROOT/'20261028/extended_vad_search'
BOOK=ROOT/'テスト採点.xlsx'


def save(data,path):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        pd.DataFrame(data).to_csv(f,index=False)


def workbook():
    # Reuse the documented legacy name mapping, without calling its 28-row reader.
    path=ROOT/'20261023/oral_answer_paper_proxy/evaluate.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    names,raw=[next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                    and any(isinstance(t,ast.Name) and t.id==key for t in n.targets))
               for key in ['WORKBOOK_NAMES','RAW_IDS']]
    pids=json.loads((ROOT/'20261022/onset_fluency_validation/private/id_map.json').read_text())
    w=openpyxl.load_workbook(BOOK,read_only=True,data_only=True)
    s=w['★考慮無し']; r=[x for x in s.iter_rows(min_row=3,values_only=True) if x[0] is not None]
    w.close()
    name_map={k:pids[v] for k,v in zip(names,raw)}|{name:pid for pid,(name,_) in PEOPLE.items()}
    assert len(r)==len(name_map)==32 and {str(x[0]).strip() for x in r}==set(name_map)
    out=[]
    for x in r:
        marks=x[1:26]
        assert len(marks)==25 and all(z in ('〇','○','×') for z in marks)
        score=np.array([int(z!='×') for z in marks],float)
        assert score.sum()==int(x[26]) and 4*score.sum()==float(x[27])
        out.append((name_map[str(x[0]).strip()],score))
    out.sort(key=lambda z:z[0]);ids=[t[0] for t in out];matrix=np.vstack([t[1] for t in out]);return ids,matrix


def points(x,mode):
    p=(x.sum(0)+1)/(len(x)+2)
    r=np.zeros(x.shape[1])
    for i,g in enumerate(x.T):
        rest=x.sum(1)-g
        if g.std()>0 and rest.std()>0:r[i]=np.corrcoef(g,rest)[0,1]
    w={'uniform':np.ones_like(p),'inverse':1/p,'linear':2-p,'discr':(2-p)*(1+.5*r)}[mode]
    assert np.isfinite(w).all() and np.min(w)>0
    return w*(100/w.sum()),p,r


def edges(values,method):
    v=np.sort(np.asarray(values,float).round(10)); n=len(v)
    if method=='fixed':return np.array([36.,56.])
    candidates=np.flatnonzero(v[1:]>v[:-1])+1
    ps=np.r_[0.,np.cumsum(v)]; sq=np.r_[0.,np.cumsum(v*v)]

    def sse(i,j):return (sq[j]-sq[i])-(ps[j]-ps[i])**2/(j-i)
    def criterion(i,j):
        g=np.array([i,j-i,n-j]); var=sse(0,i)+sse(i,j)+sse(j,n); bal=((g-n/3)**2).sum()
        return (round(var,10),round(bal,10),i,j) if method=='natural' else (round(bal,10),round(var,10),i,j)

    assert len(candidates)>=2, 'Cannot create three nonempty groups from fewer than three distinct scores.'
    i,j=min(combinations(candidates,2),key=lambda z:criterion(*z))
    return np.array([(v[i-1]+v[i])/2,(v[j-1]+v[j])/2])


def labels(score,bound):return np.searchsorted(bound,score.round(10),side='right')


def score_tables(out,ids,x):
    records=[]; person=[]; weights=[]; stability=[]; targets={}
    legacy=labels(x.sum(1)*4,[36.,56.]); n=len(ids)
    for p in SCORES:
        w,pr,r=points(x,p); s=x@w
        weights.extend(dict(scoring=p,item=i+1,correct_n=int(x[:,i].sum()),smoothed_p=pr[i],corrected_item_total_r=r[i],points=w[i]) for i in range(25))
        for b in ('natural','tertile') if p!='discr' else ('natural',):
            cuts=edges(s,b);y=labels(s,cuts);ys=[];cs=[]
            for i in range(n):
                tr=np.arange(n)!=i; w1,p1,r1=points(x[tr],p);s1=x@w1;c=edges(s1[tr],b);y1=labels(s1,c)
                ys.append(y1[i]);cs.append(c)
                stability.append(dict(scoring=p,boundary=b,excluded=ids[i],lower=c[0],upper=c[1],test_score=s1[i],
                    label_full=LABEL[y[i]],label_omitting_self=LABEL[y1[i]],label_agreement_rate_all32=float(np.mean(y1==y))))
            a=np.array(cs); targets[p,b]=(s,cuts,y)
            records.append(dict(scoring=p,boundary=b,lower=cuts[0],upper=cuts[1],
              n_low=int(sum(y==0)),n_middle=int(sum(y==1)),n_high=int(sum(y==2)),
              new4='/'.join(map(str,np.bincount(y[-4:],minlength=3))),changed_vs_36_56=int(sum(y!=legacy)),
              self_exclusion_changes=int(sum(y!=ys)),lower_min=a[:,0].min(),lower_max=a[:,0].max(),upper_min=a[:,1].min(),upper_max=a[:,1].max(),
              min_assignment_agreement=min(float(np.mean(y==labels((x@points(x[np.arange(n)!=i],p)[0]),a[i]))) for i in range(n))))
            person.extend(dict(participant_id=pid,scoring=p,boundary=b,raw_score=x[i].sum()*4,score=s[i],
                old_36_56_label=LABEL[legacy[i]],label_full_32=LABEL[y[i]],label_train_only_when_test=LABEL[ys[i]]) for i,pid in enumerate(ids))
    for name,table in [('label_boundaries.csv',records),('participant_labels.csv',person),('item_points.csv',weights),('boundary_stability_32_folds.csv',stability)]:save(table,out/name)
    save(pd.DataFrame(x.astype(int),index=ids,columns=[f'Q{i}' for i in range(1,26)]).rename_axis('participant_id').reset_index(),out/'paper_item_matrix_anonymous.csv')
    return targets


def features(out,ids):
    legacy=load('lopo32_legacy_vad',ROOT/'20261029/six_step_diagnostics/analyze.py')
    legacy.r.init();g=legacy.r.G;v,_=legacy.r.features(legacy.WIN)
    assert g['ids']==ids[:28] and v.shape==(196,3)
    old=g['d'][['participant_id','question_id','cohort',*TEXT]].copy()
    old[CORE]=v[g['aidx']];old[[f'normal_{k}' for k in CORE]]=v[g['nidx']]
    new=pd.read_csv(out.parent/'new_acoustic_features.csv')
    tx=pd.read_csv(out.parent/'new_text_features.csv')
    assert len(new)==28 and len(tx)==24 and new.groupby('participant_id').size().eq(7).all()
    normal=new[new.question_id.eq('normal')].set_index('participant_id')[CORE].add_prefix('normal_')
    z=new[new.question_id.ne('normal')].join(normal,on='participant_id').merge(tx,on=['participant_id','question_id'],validate='one_to_one')
    z['cohort']='added4'; d=pd.concat([old,z.drop(columns='asr_chars')]).sort_values(['participant_id','question_id']).reset_index(drop=True)
    assert d.participant_id.unique().tolist()==ids and d.groupby('participant_id').size().eq(6).all()
    assert set(d.question_id)=={f'q{i}' for i in range(1,7)} and not d.duplicated(['participant_id','question_id']).any()
    assert np.isfinite(d[CORE+[f'normal_{k}' for k in CORE]]).all().all()
    save(d,out/'features_192_answers.csv');return d,legacy.WIN


def aggregate(p):
    s=np.sort(p,axis=1); w=np.maximum(s[:,-1]-s[:,-2],.05);w/=w.sum()
    return w@p,w


def fit_modes(d,train,test,y):
    yt=np.repeat(y[train],6); tre=np.repeat(train,6);te=np.repeat(test,6)
    t=d[TEXT].to_numpy(float); a=d[CORE].to_numpy(float); n=d[[f'normal_{k}' for k in CORE]].to_numpy(float)
    floor=np.maximum(.1*np.median(abs(n[tre]),axis=0),.001)
    av=(a-n)/(abs(n)+floor)
    # Prior cohort’s design has verified shared six legacy prompts. No reuse of their
    # medians on the new recordings, whose actual prompt protocol is unverified.
    for q in d.question_id.unique():
        eligible=(d.cohort.ne('added4')&d.question_id.eq(q)).to_numpy()
        av[eligible]-=np.median(av[eligible&tre],axis=0)
    out={}
    for mode,x in [('text',t),('audio',av),('early',np.c_[t,av])]:
        present=np.unique(yt); p=np.zeros((sum(te),3))
        if len(present)==1:p[:,present[0]]=1
        else:
            m=make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),
                LogisticRegression(C=.1,penalty='l2',class_weight='balanced',max_iter=3000,random_state=42))
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning);m.fit(x[tre],yt)
            p[:,m.classes_]=m.predict_proba(x[te])
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
        pr,ww=aggregate(p);out[mode]=(pr,p,ww)
    out['late']=((out['text'][0]+out['audio'][0])/2,None,None)
    return out,floor


def evaluate(out,ids,x,targets,d):
    results=[];answers=[];foldrows=[]; cache={}; group=d.iloc[::6].cohort.to_numpy()
    combos=[(s,b) for s in ('uniform','inverse','linear') for b in ('natural','tertile')]
    for scope in SCOPES:
        tests=range(28) if scope=='legacy28' else range(32)
        for i in tests:
            test=np.arange(32)==i; train=~test
            if scope=='legacy28':train[28:]=False
            assert not np.any(train&test) and train.sum() in (27,31)
            for p,b in combos if scope in ('strict32','global32') else [('uniform','fixed')]:
                wt,pr,rr=points(x[train],p)
                if scope=='global32':s,cuts,y=targets[p,b]
                else:s=x@wt;cuts=edges(s[train],b);y=labels(s,cuts)
                key=(tuple(np.flatnonzero(train)),i,tuple(y[train]))
                if key not in cache:cache[key]=fit_modes(d,train,test,y)
                modes,floor=cache[key]
                count=np.bincount(y[train],minlength=3)
                foldrows.append(dict(scope=scope,scoring=p,boundary=b,participant_id=ids[i],n_train=int(train.sum()),
                    lower=cuts[0],upper=cuts[1],n_train_low=count[0],n_train_mid=count[1],n_train_high=count[2],
                    heldout_score=s[i],truth=LABEL[y[i]],**{f'floor_{k}':v for k,v in zip(CORE,floor)},
                    **{f'point_q{j+1}':v for j,v in enumerate(points(x,p)[0] if scope=='global32' else wt)}))
                if scope=='strict32':assert count.min()>0
                for mode,(pp,detail,ww) in modes.items():
                    pr=int(pp.argmax()); common=dict(scope=scope,scoring=p,boundary=b,mode=mode,participant_id=ids[i],cohort=group[i],
                                         score=s[i],truth=LABEL[y[i]])
                    results.append(dict(**common,prediction=LABEL[pr],correct=bool(pr==y[i]),**dict(zip(PROB,pp))))
                    if detail is not None:
                        for j,(pq,wq) in enumerate(zip(detail,ww)):
                            answers.append(dict(**common,question_id=f'q{j+1}',weight=wq,**dict(zip(PROB,pq))))
    df=pd.DataFrame(results);save(df,out/'participant_probabilities.csv');save(answers,out/'answer_probabilities.csv');save(foldrows,out/'fold_scoring_and_preprocessing.csv')
    assert np.allclose(df[PROB].sum(1),1) and not df.duplicated(['scope','scoring','boundary','mode','participant_id']).any()
    metrics=[]; matrices=[]
    for key,g in df.groupby(['scope','scoring','boundary','mode'],sort=False):
        groupdict=dict(zip(['scope','scoring','boundary','mode'],key))
        subs=[('all',g)] if key[0]=='legacy28' else [('all',g),('prior28',g[g.cohort.ne('added4')]),('added4',g[g.cohort.eq('added4')])]
        for sub,h in subs:
            a=confusion_matrix(h.truth,h.prediction,labels=LABEL); sums=a.sum(1); correct=int(a.trace())
            rec=np.divide(a.diagonal(),sums,out=np.full(3,np.nan),where=sums>0)
            f1=f1_score(h.truth,h.prediction,labels=LABEL[sums>0],average='macro',zero_division=0)
            metrics.append(dict(**groupdict,subset=sub,n=len(h),correct=correct,accuracy=correct/len(h),macro_f1=f1,uar=np.nanmean(rec),
                n_low=sums[0],n_mid=sums[1],n_high=sums[2],recall_low=rec[0],recall_mid=rec[1],recall_high=rec[2],
                majority_accuracy=sums.max()/len(h)))
            for i,j in np.ndindex(3,3):matrices.append(dict(**groupdict,subset=sub,truth=LABEL[i],prediction=LABEL[j],count=a[i,j],row_fraction=a[i,j]/sums[i] if sums[i] else np.nan))
    save(metrics,out/'metrics.csv');save(matrices,out/'confusion_matrices.csv')
    check=pd.DataFrame(metrics).query('scope=="legacy28" and subset=="all"').set_index('mode').correct
    assert check[['text','audio','early']].tolist()==[14,22,23],check
    print('Historical reference reproduced:',check.to_dict(),flush=True)
    return df,pd.DataFrame(metrics),pd.DataFrame(matrices)


def main():
    p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path,default=OUT);p.add_argument('--labels-only',action='store_true');a=p.parse_args()
    out=a.input_dir/('labels_preliminary' if a.labels_only else 'results');out.mkdir(parents=True,exist_ok=False)
    os.environ['MPLCONFIGDIR']=str(a.input_dir.resolve()/'cache/matplotlib')
    orig=sha(BOOK); audio={r['path']:r['sha256'] for r in source_rows()}
    ids,x=workbook(); targets=score_tables(out,ids,x)
    print(pd.read_csv(out/'label_boundaries.csv').round(3).to_string(index=False),flush=True)
    if a.labels_only:return
    d,win=features(out,ids);pr,summary,cm=evaluate(out,ids,x,targets,d)
    from lopo32_figures import figures
    figures(out,pr,summary,cm)
    assert sha(BOOK)==orig and all(sha(p)==v for p,v in audio.items())
    (out/'protocol.json').write_text(json.dumps(dict(n_people=len(ids),n_answers=len(d),days='2026-12-10 JST',
      official_sheet='★考慮無し',paper_sha256=orig,acoustic_detector=win,old_question_correction='prior 28 only, training-only reference; new protocol not assumed identical',
      probability_fusion='mean of the two person-level probabilities, 50:50, no tuning',
      fixed_reference='14/28 text,22/28 audio,23/28 early all reproduced',
      source_workbook_and_new_audio_unchanged=True,caption='Each score and boundary convention creates a different target; no external test.',
      new_alias='kekaru_q2.wav linked to P029 provisionally; filename spelling only, no speaker identity assumed verified'),ensure_ascii=False,indent=2))
    print(summary.query('scope=="strict32" and subset=="all"').round(3).to_string(index=False),flush=True)


if __name__=='__main__':main()
