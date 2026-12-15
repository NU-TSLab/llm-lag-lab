"""Fixed-model, out-of-topic pilot using existing provisional content grades."""
from itertools import product
from pathlib import Path
import sys
import json
import re

import librosa
import numpy as np
import pandas as pd
from scipy.stats import binom

from main import HERE, AA, NN, Y, N, IDS, SUBS, FEATURES, TRUTH, correction, trainmask, transform, lr, write

ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'compare_reslut/analysis_output'))
from analyze import MAIN, CORE, vad

PILOT=ROOT/'20261013'
OUT=HERE/'results'


def feature(path):
    y,sr=librosa.load(path,sr=16000,mono=True)
    assert sr==16000 and len(y)>=512
    db=20*np.log10(librosa.feature.rms(y=y,frame_length=512,hop_length=160,center=True)[0]+1e-10)
    v=vad(db,MAIN,len(y)/16000.)
    assert v['runs']>0
    return np.array([v[k] for k in CORE])


def audit_names(participants):
    p=ROOT/'20261028/extended_vad_search'
    m=pd.read_csv(p/'recording_map.csv')
    s=pd.read_csv(p/'source_hashes_private.csv').set_index('recording')
    pairs=[(r.participant_id,Path(s.loc[r.answer,'path']).name) for r in m.itertuples()]
    n=pd.read_csv(ROOT/'analysis/20261210_lopo32/private/source_manifest.csv')
    pairs.extend((r.participant_id,Path(r.path).name) for r in n[n.question_id.ne('normal')].itertuples())
    fold=lambda x:re.sub('[^a-z0-9]','',x.casefold())
    want={fold(x) for x in participants}
    return sorted({pid for pid,p in pairs if fold(Path(p).stem.rsplit('_q',1)[0]) in want})


def concord(a,y,pair):
    u,v=pair.T
    dy=np.sign(y[u]-y[v]); dz=np.sign(a[u]-a[v])
    z=(dy!=0)
    win=(dy*dz)[z]
    return int(z.sum()),(float((win+1).mean()/2) if len(win) else np.nan)


def eval_pilot():
    ratings=pd.read_csv(PILOT/'answer_content_grading/answer_ratings_24.csv')
    d=ratings[['answer_id','participant','topic','question','score','score_min','score_max']].copy()
    assert len(d)==24 and d.groupby(['participant','topic']).size().eq(6).all()
    names=dict(zip(sorted(d.participant.unique()),['E01','E02']))
    overlap=audit_names(names)
    train=np.flatnonzero(~np.isin(IDS,overlap))
    trmask=trainmask(train)
    z,imp,scaler=transform(correction(train,AA,NN),trmask)
    a=np.vstack([feature(PILOT/'audiofile'/f'{r.answer_id}.wav') for r in d.itertuples()])
    norm={x:feature(PILOT/'audiofile'/f'{x}_freevoice.wav') for x in names}
    n=np.vstack([norm[x] for x in d.participant])
    av=(a-n)/(abs(n)+np.maximum(.1*np.median(abs(NN[trmask]),axis=0),.001))
    ex=scaler.transform(imp.transform(av))
    truth=d.score.to_numpy()
    alt=np.array(list(product(*[range(lo,hi+1) for lo,hi in zip(d.score_min,d.score_max)])))
    assert any(np.array_equal(row,truth) for row in alt)
    features={f:arr for f,arr in zip(FEATURES,av.T)}
    predictions=[]
    for key,cols in SUBS.items():
        clf=lr().fit(z[trmask][:,cols],TRUTH[trmask])
        p=clf.predict_proba(ex[:,cols])
        features['model_'+key]=p[:,2]-p[:,0]
        predictions.extend(dict(model=key,speaker=names[r.participant],topic=r.topic,question=r.question,
                                provisional_score=int(r.score),p_low=v[0],p_mid=v[1],p_high=v[2],ordinal_expectation=v[2]-v[0])
                           for r,v in zip(d.itertuples(),p))
    tab=[]
    sessions=[]
    for key,df in d.groupby(['participant','topic']):
        ii=df.index.to_numpy()
        pair=np.array([(a,b) for i,a in enumerate(ii) for b in ii[i+1:]])
        sessions.append((key,pair))
    allpairs=np.vstack([pair for _,pair in sessions])
    for key,w in features.items():
        for (speaker,topic),pa in sessions:
            m,h=concord(w,truth,pa)
            tab.append(dict(method=key,speaker=names[speaker],topic=topic,distinct_grade_pairs=m,concordance=h))
        m,h=concord(w,truth,allpairs)
        scores=[concord(w,t,allpairs)[1] for t in alt]
        tab.append(dict(method=key,speaker='all',topic='all',distinct_grade_pairs=m,concordance=h,
                        min_alternative=float(np.nanmin(scores)),max_alternative=float(np.nanmax(scores)),
                        n_alternative_grading_vectors=len(alt)))
    write(OUT,'external_pilot_concordance.csv',tab)
    write(OUT,'external_pilot_predictions.csv',predictions)
    ct=pd.concat([d.drop(columns=['answer_id','participant']).assign(speaker=d.participant.map(names)),
                      pd.DataFrame(a,columns=[f'{f}_raw' for f in FEATURES]),
                      pd.DataFrame(av,columns=[f'{f}_relative' for f in FEATURES])],axis=1)
    write(OUT,'external_pilot_features.csv',ct)
    with (OUT/'external_pilot_replay.json').open('x',encoding='utf-8') as f:
        json.dump(dict(training_people=int(len(train)),matched_name_ids_excluded=overlap,external_speakers=len(names),
                       external_answers=len(d),sensitivity_grade_scenarios=len(alt)),f,indent=2)
    print(pd.DataFrame(tab).query("speaker=='all'").round(3).to_string(index=False))


def plan_sample():
    # Prospective exact binomial McNemar power under predetermined discordance and accuracy gains.
    # Binomial mixture over all possible discordant counts. No estimates from these 32 are claimed.
    from scipy.stats import binomtest
    caps=np.zeros(401,int)-1
    for m in range(1,401):
        ks=np.arange(m//2+1)
        prob=2*binom.cdf(ks,m,.5)
        ok=np.flatnonzero(prob<=.05+1e-12)
        if len(ok):
            caps[m]=int(ok[-1])
            assert binomtest(caps[m],m).pvalue<=.05
    scenarios=[]
    for d in (.20,.30,.40):
        for effect in (.10,.15,.20):
            if effect>=d:
                continue
            p=(d+effect)/(2*d)
            power=[]
            for n in range(1,401):
                m=np.arange(n+1)
                k=caps[m]
                tails=(binom.cdf(k,m,p)+binom.sf(m-k-1,m,p))*(k>=0)
                power.append(float(binom.pmf(m,n,d)@tails))
            reach=next((i+1 for i,w in enumerate(power) if w>=.8),None)
            scenarios.append(dict(assumed_p_discordant=d,assumed_accuracy_gain=effect,n_first_power_80=reach,
                                  power_if_n32=power[31],power_if_n60=power[59],power_if_n100=power[99]))
    write(OUT,'prospective_paired_sample_sizes.csv',scenarios)


if __name__=='__main__':
    eval_pilot()
    plan_sample()
