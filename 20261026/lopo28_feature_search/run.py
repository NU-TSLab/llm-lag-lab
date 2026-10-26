"""28名：二つの目的変数で、特徴選択を内包するNested LOPOを実施。"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,json,itertools,argparse,warnings
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor,as_completed
from sklearn.exceptions import ConvergenceWarning
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261022/evidence_based_improvement'));import compare as base
m=base.m
F=['response_onset_latency_seconds','continuous_speech_mean_seconds','internal_speech_ratio','pause_mean','articulation_rate','filler_rate','f0_cv','active_db_sd']
JA=['発声待ち時間','平均連続発話時間','内部発話割合','平均内部ポーズ時間','調音速度（推定）','フィラー候補率','F0変動係数','活動中音量の標準偏差']
SUB=[x for k in [1,2,3] for x in itertools.combinations(range(8),k)]+[tuple(range(8))]
SPECS=[dict(name='text',family='text',indices=[])]+[dict(name=family+'_'+'-'.join(map(str,ix)),family=family,indices=list(ix)) for family in ['audio','fusion'] for ix in SUB]

def dataset():
    d=base.dataset()
    src=pd.read_csv(ROOT/'20261022/onset_fluency_validation/answer_features_168.csv')
    cols=[c for c in [*F,*('normal_'+f for f in F)] if c in src and c not in d]
    d=d.merge(src[['participant_id','question_id',*cols]],on=['participant_id','question_id'],validate='one_to_one')
    r=pd.read_csv(ROOT/'20261023/oral_answer_content_audit/content_ratings_168.csv')
    d=d.merge(r[['participant_id','question_id','content_label','alt_label','review']],on=['participant_id','question_id'],validate='one_to_one')
    d=d.sort_values(['participant_id','question_id']).reset_index(drop=True)
    assert len(d)==168 and d.groupby('participant_id').size().eq(6).all()
    return d

def fit_split(target,excluded):
    dest=OUT/'cache'/target/('_'.join(map(str,excluded))+'.npz')
    if dest.exists():return excluded
    warnings.simplefilter('error',ConvergenceWarning)
    d=DATA; ids=IDS
    te=d[d.participant_id.isin([ids[i] for i in excluded])];tr=d[~d.participant_id.isin(te.participant_id)]
    assert not set(tr.participant_id)&set(te.participant_id)
    assert tr.participant_id.nunique()==28-len(excluded)
    x,z=base.transform(tr,te,F)
    txt=tr[base.TEXT].to_numpy(float);ztxt=te[base.TEXT].to_numpy(float)
    y=tr.true_label if target=='participant' else tr.content_label
    pred=[]
    for spec in SPECS:
        ix=spec['indices'];a=x[:,ix];b=z[:,ix]
        if spec['family']!='audio':a=np.c_[txt,a];b=np.c_[ztxt,b]
        clf=m.classifier().fit(a,y);pred.append(m.probabilities(clf,b))
    arr=np.asarray(pred).reshape(len(SPECS),len(excluded),6,3)
    # excludedは昇順。teもID順なので同じ順序。
    np.savez_compressed(dest,p=arr)
    return excluded

def init_worker():
    global DATA,IDS
    DATA=dataset();IDS=sorted(DATA.participant_id.unique())

def score(y,pr):
    c=np.zeros((3,3),int);np.add.at(c,(np.asarray(y),np.asarray(pr)),1)
    den=c.sum(0)+c.sum(1)
    f=np.divide(2*np.diag(c),den,out=np.zeros(3,float),where=den>0)
    return dict(n=int(c.sum()),correct=int(np.trace(c)),accuracy=float(np.trace(c)/c.sum()),macro_f1=float(f.mean()),middle_recall=float(c[1,1]/max(1,c[1].sum())),cm=c.tolist())

def classify(prob,target):
    if target=='answer':return prob.argmax(-1).reshape(-1)
    return np.array([m.aggregate(p).argmax() for p in prob])

def key_for(j,scores):
    s=scores[j];return (s['accuracy'],s['macro_f1'],-len(SPECS[j]['indices']),-j)

def analyze(target):
    d=DATA; ids=IDS; labels={x:i for i,x in enumerate(m.LABELS)}
    truth=d.true_label if target=='participant' else d.content_label
    yy=truth.map(labels).to_numpy().reshape(28,6)
    y=yy[:,0] if target=='participant' else yy.ravel()
    outer=np.zeros((28,len(SPECS),6,3)); inner=np.zeros((28,28,len(SPECS),6,3))
    for i in range(28):outer[i]=np.load(OUT/'cache'/target/f'{i}.npz')['p'][:,0]
    for i,j in itertools.combinations(range(28),2):
        a=np.load(OUT/'cache'/target/f'{i}_{j}.npz')['p'];inner[i,j]=a[:,1];inner[j,i]=a[:,0]
    fixed=[];fixed_predictions={}
    for j,spec in enumerate(SPECS):
        pp=classify(outer[:,j],target);fixed_predictions[j]=pp
        fixed.append(dict(target=target,model=spec['name'],features='|'.join(F[k] for k in spec['indices']),**score(y,pp)))
    pd.DataFrame(fixed).to_csv(OUT/f'{target}_fixed_conditions.csv',index=False,encoding='utf-8-sig')
    fams={'audio':[j for j,s in enumerate(SPECS) if s['family']=='audio'],
          'fusion':[j for j,s in enumerate(SPECS) if s['family']=='fusion'],
          'text_or_fusion':[j for j,s in enumerate(SPECS) if s['family']!='audio']}
    chosen=[];allpred={};freq=[]
    for family,candidates in fams.items():
        preds=[]
        for i in range(28):
            others=[k for k in range(28) if k!=i]
            yt=yy[others,0] if target=='participant' else yy[others].ravel()
            ss={j:score(yt,classify(inner[i,others,j],target)) for j in candidates}
            j=max(candidates,key=lambda j:key_for(j,ss)); spec=SPECS[j]
            preds.extend(classify(outer[i:i+1,j],target).tolist())
            chosen.append(dict(target=target,family=family,heldout=ids[i],model=spec['name'],features='|'.join(F[k] for k in spec['indices']),inner_accuracy=ss[j]['accuracy'],inner_f1=ss[j]['macro_f1']))
        allpred['nested_'+family]=np.array(preds)
        selections=[x for x in chosen if x['family']==family]
        for f,name in zip(F,JA):freq.append(dict(target=target,family=family,feature=f,feature_ja=name,count=sum(f in x['features'].split('|') for x in selections),folds=28))
    allpred['text']=fixed_predictions[0]
    for family in ['audio','fusion']:
        idx=max(fams[family],key=lambda j:(fixed[j]['accuracy'],fixed[j]['macro_f1'],-len(SPECS[j]['indices']),-j))
        allpred['exploratory_best_'+family]=fixed_predictions[idx]
        for refname in [family+'_0-1-2']:
            j=next(j for j,s in enumerate(SPECS) if s['name']==refname);allpred['fixed3_'+family]=fixed_predictions[j]
    # ベースラインは外側学習のみの多数決。回答では質問別多数決も。
    maj=[];qmaj=[]
    for i in range(28):
        train=np.delete(yy,i,axis=0)
        mode=int(np.bincount(train.ravel(),minlength=3).argmax())
        maj.extend([mode]*(1 if target=='participant' else 6))
        if target=='answer':qmaj.extend([int(np.bincount(train[:,q],minlength=3).argmax()) for q in range(6)])
    allpred['majority']=np.array(maj)
    if qmaj:allpred['question_majority']=np.array(qmaj)
    rows=[];predrows=[];cis=[]
    rng=np.random.default_rng(20261026)
    for name,pp in allpred.items():
        rows.append(dict(target=target,method=name,**score(y,pp)))
        baseline=allpred['text'];diff=((pp==y).astype(float)-(baseline==y).astype(float)).reshape(28,-1).mean(1)
        boot=diff[rng.integers(0,28,(10000,28))].mean(1)
        cis.append(dict(target=target,method=name,improved=int(((pp==y)&(baseline!=y)).sum()),worsened=int(((pp!=y)&(baseline==y)).sum()),delta=diff.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
        for k,(t,p) in enumerate(zip(y,pp)):
            i=k if target=='participant' else k//6
            predrows.append(dict(target=target,method=name,participant_id=ids[i],question_id='' if target=='participant' else f'q{k%6+1}',truth=m.LABELS[t],predicted=m.LABELS[p],correct=int(t==p)))
    pd.DataFrame(rows).to_csv(OUT/f'{target}_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(predrows).to_csv(OUT/f'{target}_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(chosen).to_csv(OUT/f'{target}_selections.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(freq).to_csv(OUT/f'{target}_selection_frequency.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(cis).to_csv(OUT/f'{target}_paired_changes.csv',index=False,encoding='utf-8-sig')
    # 全固定条件で同じ文脈の追加前後を対比較（探索用）
    lookup={(s['family'],tuple(s['indices'])):j for j,s in enumerate(SPECS)}
    effects=[]
    for family in ['audio','fusion']:
        for k,f in enumerate(F):
            diffs=[]
            for sub in [(),*SUB]:
                if k in sub or len(sub)>2:continue
                j0=0 if family=='fusion' and not sub else lookup.get((family,sub))
                j1=lookup.get((family,tuple(sorted((*sub,k)))))
                if j0 is not None and j1 is not None:diffs.append(fixed[j1]['accuracy']-fixed[j0]['accuracy'])
            effects.append(dict(target=target,family=family,feature=f,feature_ja=JA[k],comparisons=len(diffs),mean_delta=np.mean(diffs),median_delta=np.median(diffs),positive=sum(x>0 for x in diffs),negative=sum(x<0 for x in diffs)))
    pd.DataFrame(effects).to_csv(OUT/f'{target}_addition_effects.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(rows).drop(columns='cm').to_string(index=False),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=4);ap.add_argument('--target',choices=['both','answer','participant'],default='both');args=ap.parse_args()
    init_worker()
    protocol={'features':dict(zip(F,JA)),'subsets':'8候補から1～3特徴の全92組合せ＋8特徴全て','model_conditions':len(SPECS),'C':.1,'selection':'内側LOPO Accuracy優先、Macro-F1、少数特徴、候補順の順で同点解消','aggregation':'被験者目的のみ6回答確率を既存の確信度加重平均。回答目的では集約なし。','split':'外側27名学習→1名評価、内側26名学習→1名評価。二人除外キャッシュを再利用。','limitations':'両群は既視の探索データ。回答内容ラベルはAI暫定。全特徴・全分類器の上限ではない。','sources':{str(p.relative_to(ROOT)):m.sha256(p) for p in [ROOT/'20261022/onset_fluency_validation/answer_features_168.csv',ROOT/'20261023/oral_answer_content_audit/content_ratings_168.csv']}}
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    DATA.to_csv(OUT/'input_anonymous.csv',index=False,encoding='utf-8-sig')
    DATA[F].corr(method='spearman').to_csv(OUT/'raw_feature_correlations.csv',encoding='utf-8-sig')
    for target in (['answer','participant'] if args.target=='both' else [args.target]):
        (OUT/'cache'/target).mkdir(parents=True,exist_ok=True)
        splits=[(i,) for i in range(28)]+list(itertools.combinations(range(28),2))
        with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker) as pool:
            jobs=[pool.submit(fit_split,target,ex) for ex in splits]
            for done,f in enumerate(as_completed(jobs),1):
                f.result()
                if done%10==0 or done==len(jobs):print(target,done,'/',len(jobs),flush=True)
        analyze(target)
