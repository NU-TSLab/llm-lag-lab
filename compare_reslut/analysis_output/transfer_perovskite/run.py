"""Replay baseline and test all 1,023 audio subsets on the available 32 speakers."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from time import monotonic
import json
import multiprocessing as mp
import sys
import warnings

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from analyze import ROOT, CORE, MAIN, vad, file_sha, sources
from extra_correlations import measure, LABEL as FEATURE_LABELS

LEGACY=ROOT/'20261028/extended_vad_search'
SAVED=ROOT/'analysis/20261210_lopo32/results'
COMPARE=HERE.parent/'extra_correlations/条件と追加特徴の相関_全20候補.csv'
TEXT=('sentence_score','vocabulary_score')
CLASSES=np.array(['低','中','高'])
NAMES={'onset':'発声待ち時間','run_mean':'平均連続発話時間','ratio':'内部発話割合',
       'sentence_score':'文章難易度','vocabulary_score':'専門語彙難易度',**FEATURE_LABELS}
FOLDS={}
SUBSETS=[]
Y=None


def write(frame,out,name):
    pd.DataFrame(frame).to_csv(out/name,index=False,encoding='utf-8-sig',mode='x')


def load_d():
    d=pd.read_csv(SAVED/'features_192_answers.csv').sort_values(['participant_id','question_id']).reset_index(drop=True)
    book=pd.read_csv(SAVED/'paper_item_matrix_anonymous.csv').set_index('participant_id',verify_integrity=True)
    ids=d.participant_id.unique()
    scores=book.loc[ids,[f'Q{i}' for i in range(1,26)]].sum(axis=1).to_numpy(int)*4
    assert len(ids)==32 and d.groupby('cohort').participant_id.nunique().to_dict()==dict(old20=20,new8=8,added4=4)
    assert np.array_equal(d.cohort.eq('added4').to_numpy()[::6],np.arange(32)>=28)
    assert (d.question_id.to_numpy().reshape(32,6)==np.array([f'q{i}' for i in range(1,7)])).all()
    return d,ids,scores,np.searchsorted([36,56],scores,side='right')


def extract_one(args):
    rid,p,sha=args
    path=Path(p)
    assert path.is_file() and file_sha(path)==sha,rid
    y,sr=librosa.load(path,sr=16000,mono=True)
    assert sr==16000 and len(y)>=512,rid
    db=20*np.log10(librosa.feature.rms(y=y,frame_length=512,hop_length=160,center=True)[0]+1e-10)
    main=vad(db,MAIN,sf.info(path).duration)
    assert main['runs']>0,rid
    more=measure(y)
    for column in set(main)&set(more):
        assert np.isclose(main[column],more[column],atol=1e-12,rtol=0),(rid,column)
    return dict(recording=rid,**(main|more))


def extract(d,features,out,workers):
    rm=pd.read_csv(LEGACY/'recording_map.csv')
    sm=pd.read_csv(LEGACY/'source_hashes_private.csv')[['recording','path','sha256']]
    new=pd.read_csv(SAVED.parent/'private/source_manifest.csv').copy()
    new['recording']=np.arange(len(new))+int(sm.recording.max())+1
    base_id=new.loc[new.question_id.eq('normal')].set_index('participant_id',verify_integrity=True).recording
    ans_id=new.loc[new.question_id.ne('normal'),['participant_id','question_id','recording']].rename(columns={'recording':'answer'})
    ans_id['baseline']=ans_id.participant_id.map(base_id)
    assert len(ans_id)==24 and len(base_id)==4 and ans_id.baseline.notna().all()
    rm=pd.concat([rm,ans_id]).set_index(['participant_id','question_id'],verify_integrity=True)
    rm=rm.loc[pd.MultiIndex.from_frame(d[['participant_id','question_id']])]
    sm=pd.concat([sm,new[['recording','path','sha256']]]).set_index('recording',verify_integrity=True)
    source=sorted(set(rm.answer)|set(rm.baseline))
    assert len(source)==224 and len(set(sm.loc[source].sha256))==224
    args=[(i,sm.loc[i,'path'],sm.loc[i,'sha256']) for i in source]
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        raw=list(pool.map(extract_one,args,chunksize=3))
    raw=pd.DataFrame(raw).set_index('recording',verify_integrity=True)
    ans=raw.loc[rm.answer,[*CORE,*features]].reset_index(drop=True)
    base=raw.loc[rm.baseline,[*CORE,*features]].reset_index(drop=True)
    core_diff=max(np.max(np.abs(ans[list(CORE)].to_numpy()-d[list(CORE)].to_numpy())),
                  np.max(np.abs(base[list(CORE)].to_numpy()-d[[f'normal_{k}' for k in CORE]].to_numpy())))
    assert core_diff<1e-10,core_diff
    raw_named=pd.concat([d[['participant_id','question_id','cohort']],ans,base.add_prefix('normal_')],axis=1)
    write(raw_named,out,'ペロブスカイト_回答別特徴.csv')
    match_names={k['file'].name.rsplit('_q',1)[0].casefold() for k in sources()}
    stems=pd.Series([Path(sm.loc[i,'path']).stem.rsplit('_q',1)[0].casefold() for i in rm.answer],index=rm.index)
    names=pd.DataFrame({'matched':stems.isin(match_names).to_numpy(),'cohort':d.cohort.to_numpy(),
                        'participant_id':d.participant_id.to_numpy()})
    matches=names.groupby(['cohort','participant_id']).matched.any().groupby('cohort').sum().astype(int).to_dict()
    coverage=pd.DataFrame({'feature':features,'回答有効件数':[int(ans[k].notna().sum()) for k in features],
                           '基準有効人数':[int(base[k].iloc[::6].notna().sum()) for k in features]})
    write(coverage,out,'特徴欠損の確認.csv')
    return ans.to_numpy(float),base.to_numpy(float),dict(max_raw_core_difference=float(core_diff),
        source_wavs_checked=len(source),wording_experiment_matching_names_by_cohort=matches)


def model():
    return LogisticRegression(C=.1,penalty='l2',class_weight='balanced',max_iter=3000,random_state=42)


def ready(x,tr):
    imp=SimpleImputer(strategy='median',keep_empty_features=True).fit(x[tr])
    x=imp.transform(x)
    sc=RobustScaler().fit(x[tr])
    z=sc.transform(x)
    assert np.isfinite(z).all()
    return z


def corrected(d,a,b,tr,audit):
    def med(m):
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',r'All-NaN slice encountered',RuntimeWarning)
            return np.nan_to_num(np.nanmedian(m,axis=0),nan=0.,posinf=0.,neginf=0.)
    eps=np.maximum(.1*med(abs(b[tr])),.001)
    v=(a-b)/(np.abs(b)+eps)
    v[:,np.isnan(v[tr]).all(axis=0)]=0
    for q in d.question_id.unique():
        flag=(d.question_id.eq(q)&d.cohort.ne('added4')).to_numpy()
        v[flag]-=med(v[flag&tr])
    audit.extend(np.isnan(v[tr]).sum(axis=0).tolist())
    return ready(v,tr)


def prepare_folds(d,a,b,truth):
    global Y
    n=len(truth)
    Y=np.repeat(truth,6)
    old=d.cohort.to_numpy()[::6]!='added4'
    folds=[('lopo32',np.arange(n)!=i,np.array([i])) for i in range(n)]
    folds += [('lopo28',old & (np.arange(n)!=i),np.array([i])) for i in np.flatnonzero(old)]
    folds += [('old28_to_added4',old,np.flatnonzero(~old))]
    for key,(scope,tr,test) in enumerate(folds):
        assert not tr[test].any() and np.isin(np.arange(3),truth[tr]).all()
        rows=np.repeat(tr,6)
        te=(test[:,None]*6+np.arange(6)).flatten()
        audit=[]
        FOLDS[key]=(scope,test,rows,te,corrected(d,a,b,rows,audit),ready(d[list(TEXT)].to_numpy(float),rows))


def learning(x,tr,te):
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        lr=model().fit(np.ascontiguousarray(x[tr]),Y[tr])
    assert np.array_equal(lr.classes_,np.arange(3))
    pp=lr.predict_proba(np.ascontiguousarray(x[te])).reshape(-1,6,3)
    ps=np.sort(pp,axis=2)
    w=np.maximum(ps[:,:,2]-ps[:,:,1],.05)
    return (w[:,:,None]*pp).sum(1)/w.sum(1)[:,None]


def verify_replay(ids,truth):
    zz=pd.read_csv(SAVED/'participant_probabilities.csv').query("scope in ['legacy28','fixed32'] and scoring=='uniform' and boundary=='fixed'")
    zz=zz.set_index(['scope','mode','participant_id'],verify_integrity=True)
    maxerr={'audio':0.,'text':0.}
    for scope,test,tr,te,a,t in FOLDS.values():
        if scope not in ('lopo28','lopo32'):
            continue
        for mode,x in [('audio',a[:,:3]),('text',t)]:
            p=learning(x,tr,te)
            saved=zz.loc['fixed32' if scope=='lopo32' else 'legacy28'].loc[mode].loc[ids[test]]
            assert np.array_equal(saved.truth,CLASSES[truth[test]])
            err=float(np.max(np.abs(p-saved[['p_low','p_mid','p_high']].to_numpy(float))))
            assert err<=1e-10,(mode,ids[test],err)
            maxerr[mode]=max(maxerr[mode],err)
    return maxerr


def evaluate_fold(key):
    scope,test,tr,te,a,t=FOLDS[key]
    # Imputation and scaling are columnwise. Slicing after the fold's
    # transforms is identical to fitting those transforms on each subset.
    p=[learning(t,tr,te),learning(a[:,:3],tr,te)]
    for _,indices in SUBSETS:
        p.append(learning(a[:,indices],tr,te))
    out=np.array(p)
    assert np.isfinite(out).all() and np.allclose(out.sum(-1),1.)
    return scope,test,out


def store_results(out,route,probs,inds,ids,scores,truth,spec):
    actual=truth[inds]
    pred=probs.argmax(2)
    count=np.array([(actual==k).sum() for k in range(3)])
    present=count>0
    pair_idx=3*actual+pred
    cm=(pair_idx[:,:,None]==np.arange(9)).sum(1).reshape(len(probs),3,3)
    diag=cm.diagonal(axis1=1,axis2=2)
    support=cm.sum(1)
    recall=np.divide(diag,count,out=np.full(diag.shape,np.nan),where=count>0)
    macro=(2*diag[:,present]/(support+count)[:,present]).mean(1)
    acc=diag.sum(1)/len(inds)
    compared=(pred==actual).astype(int)-(pred[1]==actual).astype(int)
    metrics=spec.assign(route=route,n=len(inds),correct=diag.sum(1),accuracy=acc,macro_f1=macro,uar=np.nanmean(recall,axis=1),
                        n_low=count[0],n_mid=count[1],n_high=count[2],low_correct=diag[:,0],mid_correct=diag[:,1],
                        high_correct=diag[:,2],low_recall=recall[:,0],mid_recall=recall[:,1],high_recall=recall[:,2],
                        improved_vs_audio3=(compared>0).sum(1),worsened_vs_audio3=(compared<0).sum(1))
    metrics['rank_exploratory']=pd.NA
    only=metrics[metrics.kind=='candidate']
    ranked=only.sort_values(['correct','macro_f1','n_features','order'],ascending=[False,False,True,True],kind='stable')
    metrics.loc[ranked.index,'rank_exploratory']=np.arange(1,len(ranked)+1)
    metrics=metrics.sort_values(['rank_exploratory','order'],na_position='first')
    write(metrics,out,f'{route}_全組合せ精度.csv')
    for_comp=pd.DataFrame(dict(subset_id=np.repeat(spec.subset_id,len(inds)),participant_id=np.tile(ids[inds],len(spec)),
                        score=np.tile(scores[inds],len(spec)),truth=np.tile(CLASSES[actual],len(spec)),
                        predicted=CLASSES[pred.flatten()],p_low=probs[:,:,0].flatten(),p_mid=probs[:,:,1].flatten(),
                        p_high=probs[:,:,2].flatten()))
    write(for_comp,out,f'{route}_被験者別予測.csv')
    conf=pd.DataFrame(dict(subset_id=np.repeat(spec.subset_id,9),truth=np.tile(np.repeat(CLASSES,3),len(spec)),
                           predicted=np.tile(CLASSES,3*len(spec)),count=cm.flatten()))
    write(conf,out,f'{route}_混同行列.csv')
    assert len(only)==1023 and cm.sum()==len(inds)*1025
    return metrics


def main(out,workers):
    assert not out.exists() and out.resolve().parent==HERE
    out.mkdir(mode=0o700)
    d,ids,scores,truth=load_d()
    feats=pd.read_csv(COMPARE).sort_values('rank').iloc[:10]
    requested=('pause_median','centroid_median','pause_mean','pause_count','pause_p90','active_seconds','whole_ratio',
               'level_iqr','long_pauses_per_min','pitch_iqr_st')
    assert tuple(feats.feature)==requested
    write(feats,out,'探索対象_別収録上位10特徴.csv')
    aa,bb,audit=extract(d,requested,out,workers)
    prepare_folds(d,aa,bb,truth)
    audit['probability_replay_max_abs_error']=verify_replay(ids,truth)
    (out/'照合結果.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Baseline replay verified:',audit,flush=True)
    for n in range(1,11):
        for feature_index in combinations(range(10),n):
            SUBSETS.append((tuple(requested[k] for k in feature_index),np.array(feature_index)+3))
    rows=[]
    for j,names in enumerate([TEXT,CORE]+[f for f,_ in SUBSETS]):
        key='text2' if j==0 else 'audio3' if j==1 else f'S{j-1:04d}'
        rows.append(dict(subset_id=key,kind='reference' if j<2 else 'candidate',order=j,
                         features='+'.join(names),features_ja='＋'.join(NAMES[x] for x in names),n_features=len(names)))
    spec=pd.DataFrame(rows)
    destinations={'lopo32':np.arange(32),'lopo28':np.arange(28),'old28_to_added4':np.arange(28,32)}
    cubes={k:np.full((len(spec),len(v),3),np.nan) for k,v in destinations.items()}
    begin=monotonic()
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        for j,(scope,i,p) in enumerate(pool.map(evaluate_fold,list(FOLDS),chunksize=1),1):
            cubes[scope][:,i-destinations[scope][0],:]=p
            if j%7==0 or j==len(FOLDS):
                print(f'Completed {j}/{len(FOLDS)} training folds, {monotonic()-begin:.1f}s',flush=True)
    tables={}
    for k,cube in cubes.items():
        assert np.isfinite(cube).all()
        tables[k]=store_results(out,k,cube,destinations[k],ids,scores,truth,spec)
    selected=str(tables['lopo28'].loc[tables['lopo28'].rank_exploratory.eq(1),'subset_id'].iat[0])
    best=str(tables['lopo32'].loc[tables['lopo32'].rank_exploratory.eq(1),'subset_id'].iat[0])
    comparison=[]
    for k,t in tables.items():
        options=['text2','audio3',selected,best]
        active=t.set_index('subset_id').loc[list(dict.fromkeys(options))].reset_index()
        active['selected_in_lopo28']=active.subset_id.eq(selected)
        active['selected_in_lopo32']=active.subset_id.eq(best)
        comparison.append(active)
    both=pd.concat(comparison,ignore_index=True)
    write(both,out,'基準と採用候補の比較.csv')
    print(both[['route','subset_id','features','correct','mid_correct','macro_f1']].to_string(index=False),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'results32')
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    main(args.out,args.workers)
