"""Speaker mean/deviation discrimination, subset aggregation, and rank concordance."""
from pathlib import Path
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import argparse, json, os, sys, time, hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

CODE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('PERSON_LEVEL_OUT',str(CODE))).resolve()
assert OUT==CODE or CODE in OUT.parents
ROOT=CODE.parents[1]; T=OUT/'tables'
sys.path.insert(0,str(CODE.parent/'20261212_evidence2'))
import common as c
from common import IDS,S,Y,COHORT,PROB,LABEL,COL,FEATURES,trainmask,xmat,lr,aggregate,metric,paired,bh,rho,pc_interval,rand_p
SEED=20261214; B=10000
ARCH=c.SRC/'results'
MODES={'text2':'text','audio3':'audio','joint5':'early'}
MAPPING=CODE.parent/'20261212_item_link/mapping_draft.csv'
MAPPING_SHA='64e1c4d0b3ddd54002cf16749abd860c1eadac86a53a6c15d696cc3bc604dae9'

def save(name,x):
    pd.DataFrame(x).to_csv(T/name,index=False,encoding='utf-8-sig',mode='x')
def read(name):return pd.read_csv(T/name)
def dump(name,x):
    with (T/name).open('x',encoding='utf-8') as fh:json.dump(x,fh,indent=2,ensure_ascii=False)
def require():
    assert json.loads((T/'replay.json').read_text())['passed']
    assert hashlib.sha256(MAPPING.read_bytes()).hexdigest()==MAPPING_SHA

def preprocess(tr,scheme):
    flat=xmat(tr);trr=trainmask(tr)
    imp=SimpleImputer(strategy='median',keep_empty_features=True).fit(flat[trr])
    x=imp.transform(flat).reshape(32,6,5)
    if scheme=='person_average':x=np.broadcast_to(x.mean(1,keepdims=True),x.shape)
    if scheme=='within_deviation':x=x-x.mean(1,keepdims=True)
    flat=x.reshape(-1,5)
    return RobustScaler().fit(flat[trr]).transform(flat).reshape(32,6,5)

def modes_eval(size,scheme):
    for i in range(size):
        t=np.delete(np.arange(size),i);x=preprocess(t,scheme)
        med=[float(np.median(S[t][Y[t]==k])) for k in range(3)]
        for m,cols in COL.items():
            a=x[t][:,:,cols].reshape(-1,len(cols)); b=x[i][:,cols]
            mdl=lr().fit(a,np.repeat(Y[t],6))
            p=mdl.predict_proba(b);prob,w=aggregate(p)
            yield i,m,p,prob,w,med

def base():
    assert hashlib.sha256(MAPPING.read_bytes()).hexdigest()==MAPPING_SHA
    query='scope in ["legacy28","fixed32"] and scoring=="uniform" and boundary=="fixed" and mode in ["text","audio","early"]'
    ap=pd.read_csv(ARCH/'answer_probabilities.csv').query(query).set_index(['scope','mode','participant_id','question_id'],verify_integrity=True).sort_index()
    pp=pd.read_csv(ARCH/'participant_probabilities.csv').query(query).set_index(['scope','mode','participant_id'],verify_integrity=True).sort_index()
    val=[];out=[];answers=[]
    for size,scope in [(28,'legacy28'),(32,'fixed32')]:
        maxd=0.
        for i,m,p,prob,w,med in modes_eval(size,'current'):
            pid=IDS[i];key=(scope,MODES[m],pid)
            a=ap.loc[(*key,slice(None)),:].sort_index(); row=pp.loc[key]
            assert list(a.index.get_level_values('question_id'))==[f'q{j+1}' for j in range(6)]
            assert set(a.truth)=={row.truth}=={LABEL[Y[i]]}
            assert row.prediction==LABEL[prob.argmax()] and row.score==S[i]
            for u,v in [(a[PROB].to_numpy(),p),(a.weight.to_numpy(),w),(row[PROB].to_numpy(float),prob)]:
                np.testing.assert_allclose(u,v,atol=1e-10,rtol=0);maxd=max(maxd,float(np.max(np.abs(u-v))))
            out.append(rec(size,'current',i,m,prob,med))
            for j in range(6):
                answers.append(dict(cohort_size=size,model=m,participant_id=pid,question_id=f'q{j+1}',weight=w[j],**dict(zip(PROB,p[j]))))
        val.append(dict(cohort_size=size,n_subject_models=3*size,n_answer_models=18*size,max_abs_difference=maxd))
    save('replay_people.csv',out);save('replay_answers.csv',answers)
    dump('replay.json',dict(passed=True,scopes=val,mapping_sha256=MAPPING_SHA))

def rec(size,scheme,i,m,prob,med):
    return dict(cohort_size=size,condition=scheme,participant_id=IDS[i],model=m,cohort=COHORT[i],score=S[i],truth=int(Y[i]),
                pred=prob.argmax(),expected=prob@np.array(med),**dict(zip(PROB,prob)),**dict(zip(['median_low','median_mid','median_high'],med)))

def macro(a,y):
    aa=[]
    for k in range(3):
        pp=(a==k); yy=(y==k)
        den=pp.sum(-1)+yy.sum(-1); tp=(pp&yy).sum(-1)
        aa.append(np.divide(2.*tp,den,out=np.zeros_like(den,dtype=float),where=den>0))
    return np.mean(aa,axis=0)

def stat_rows(size,z):
    ids=z.participant_id.unique(); assert len(ids)==size
    rg=np.random.default_rng(SEED+size)
    b=rg.integers(size,size=(B,size)); s=rg.integers(2,size=(B,size)).astype(bool)
    mid=(Y[:size]==1); mb=rg.integers(mid.sum(),size=(B,mid.sum()))
    cmp=[]; res=[]
    for mode,g in z.groupby('model',sort=False):
        base=g.query('condition=="current"').sort_values('participant_id')
        y=base.truth.to_numpy();score=base.score.to_numpy();ap=base.pred.to_numpy();ae=base.expected.to_numpy()
        for style,h in g.groupby('condition',sort=False):
            h=h.sort_values('participant_id');assert base.participant_id.tolist()==h.participant_id.tolist()
            pp=h.pred.to_numpy();exp=h.expected.to_numpy()
            mm=dict(**metric(y,pp)[0],mae=float(np.abs(exp-score).mean()),spearman=float(rho(exp,score)))
            ri={'accuracy':np.mean(pp[b]==y[b],axis=1),'mid_recall':np.mean(pp[mid][mb]==1,axis=1),
                'macro_f1':macro(pp[b],y[b]),'mae':np.abs(exp[b]-score[b]).mean(1),'spearman':rho(exp[b],score[b])}
            res.append(dict(cohort_size=size,model=mode,condition=style,**mm,**{f'{k}_ci_{l}':v for k,t in ri.items() for l,v in zip(('low','high'),pc_interval(t))}))
            if style=='current':continue
            for name,z0,z1,t,q in [('accuracy',ap,pp,y,b),('mid_recall',ap[mid],pp[mid],y[mid],mb)]:
                cmp.append(dict(cohort_size=size,model=mode,condition=style,measure=name,**paired(z0,z1,t,q)))
            for name,z0,z1,t,f in [('macro_f1',ap,pp,y,macro),('mae',ae,exp,score,lambda u,v:abs(u-v).mean(-1)),('spearman',ae,exp,score,rho)]:
                obs=float(f(z1,t)-f(z0,t));boot=f(z1[b],t[b])-f(z0[b],t[b]);lo,hi=pc_interval(boot)
                a=np.where(s,z1,z0);z2=np.where(s,z0,z1)
                cmp.append(dict(cohort_size=size,model=mode,condition=style,measure=name,n=size,diff=obs,ci_low=lo,ci_high=hi,p=rand_p(f(z2,t)-f(a,t),obs)))
    q=pd.DataFrame(cmp);q['q']=q.groupby('measure').p.transform(bh)
    return res,q

def models():
    base=read('replay_people.csv');rs=[];qs=[];records=[]
    for size in (28,32):
        z=base[base.cohort_size.eq(size)]
        rows=[]
        for sch in ('person_average','within_deviation'):
            for i,m,p,prob,w,med in modes_eval(size,sch):
                if sch=='person_average':
                    np.testing.assert_allclose(p,np.repeat(p[:1],6,axis=0),rtol=0,atol=1e-13)
                rows.append(rec(size,sch,i,m,prob,med))
        zz=pd.concat([z,pd.DataFrame(rows)]); records.append(zz)
        r,q=stat_rows(size,zz);rs.extend(r);qs.append(q)
    save('conditions_predictions.csv',pd.concat(records));save('conditions_metrics.csv',rs);save('conditions_paired.csv',pd.concat(qs))

DEV=None
def chance_job(y):
    size=len(y); a=np.zeros(3,int)
    for i in range(size):
        t=np.delete(np.arange(size),i)
        for j,cols in enumerate(COL.values()):
            train,test=DEV[i][j]
            m=lr().fit(train,np.repeat(y[t],6))
            pp,_=aggregate(m.predict_proba(test))
            a[j]+=(pp.argmax()==y[i])
    return a

def chance():
    global DEV
    q=read('conditions_metrics.csv')
    stats=[];all_rows=[]
    for size in (28,32):
        DEV=[]
        for i in range(size):
            tr=np.delete(np.arange(size),i)
            x=preprocess(tr,'within_deviation');row=[]
            for cols in COL.values():
                row.append((x[tr][:,:,cols].reshape(-1,len(cols)),x[i][:,cols]))
            DEV.append(row)
        seed=SEED+100+size;rg=np.random.default_rng(seed)
        labs=[rg.permutation(Y[:size]) for _ in range(1000)]
        with ProcessPoolExecutor(8,mp_context=get_context('fork')) as pool:
            z=np.array(list(pool.map(chance_job,labs,chunksize=4)))
        all_rows.append(pd.DataFrame(z,columns=list(COL)).assign(cohort_size=size,trial=np.arange(1,1001)))
        for j,m in enumerate(COL):
            obs=int(q.query('cohort_size==@size and model==@m and condition=="within_deviation"').correct.iloc[0])
            null=z[:,j]; ge=int(sum(null>=obs))
            stats.append(dict(cohort_size=size,model=m,observed=obs,majority=int(sum(Y[:size]==0)),null_mean=null.mean(),
                              null_95th=np.quantile(null,.95),exceed=ge,p=(1+ge)/1001,seed=seed))
        print('1000 deviation permutations complete',size,flush=True)
    a=pd.DataFrame(stats);a['q']=a.groupby('cohort_size').p.transform(bh)
    save('deviation_permutation_summary.csv',a);save('deviation_permutation_trials.csv',pd.concat(all_rows))

def subsets():
    saved=read('replay_people.csv');ans=read('replay_answers.csv')
    draws=[];stats=[]
    for size in (28,32):
        rg=np.random.default_rng(SEED+200+size); order=rg.random((500,size,6)).argsort(-1)
        for m in COL:
            tab=ans.query('cohort_size==@size and model==@m').sort_values(['participant_id','question_id'])
            s=saved.query('cohort_size==@size and model==@m').sort_values('participant_id')
            p=tab[PROB].to_numpy().reshape(size,6,3);w=tab.weight.to_numpy().reshape(size,6)
            med=s[['median_low','median_mid','median_high']].to_numpy()
            for k in range(1,7):
                mask=(np.arange(6)<k)[order.argsort(-1)]
                a=w[None,:,:]*mask; a/=a.sum(-1,keepdims=True)
                pool=np.einsum('bnq,nqc->bnc',a,p)
                ex=np.einsum('bnc,nc->bn',pool,med)
                cor=(pool.argmax(-1)==Y[:size]).sum(-1); mae=abs(ex-S[:size]).mean(-1)
                if k==6:
                    np.testing.assert_allclose(ex,np.broadcast_to(s.expected.to_numpy(),ex.shape),rtol=0,atol=1e-10)
                    assert np.all(cor==(s.pred==s.truth).sum())
                draws.append(pd.DataFrame(dict(cohort_size=size,model=m,k=k,trial=np.arange(1,501),correct=cor,mae=mae)))
                stats.append(dict(cohort_size=size,model=m,k=k,mean_correct=cor.mean(),correct_low=pc_interval(cor)[0],correct_high=pc_interval(cor)[1],
                                  mean_mae=mae.mean(),mae_low=pc_interval(mae)[0],mae_high=pc_interval(mae)[1],seed=SEED+200+size))
    save('answer_count_draws.csv',pd.concat(draws));save('answer_count_summary.csv',stats)

def kendall_w(z,use_ranks=False):
    n,k=z.shape[-2:]
    r=z if use_ranks else rankdata(z,axis=-2)
    # k*n*(n^2-1)/12 is the sum of rank variances without ties;
    # replacing it by the observed sum implements the tie correction.
    t=r-(n+1)/2
    return (t.sum(-1)**2).sum(-1)/(k*(t*t).sum((-2,-1)))

def concordance():
    rows=[];pairs=[]
    for size in (28,32):
        a=np.array([xmat(np.delete(np.arange(size),i)).reshape(32,6,5)[i] for i in range(size)])
        rg=np.random.default_rng(SEED+300+size)
        boot=rg.integers(size,size=(B,size)); sh=rg.random((B,size,6)).argsort(axis=1)
        for j,k in enumerate(FEATURES):
            z=a[:,:,j]; ranks=rankdata(z,axis=0)
            ww=kendall_w(ranks,True); null=kendall_w(np.take_along_axis(np.broadcast_to(ranks,sh.shape),sh,axis=1),True)
            lo,hi=pc_interval(kendall_w(z[boot]))
            rows.append(dict(cohort_size=size,feature=k,w=ww,ci_low=lo,ci_high=hi,p=(1+int(sum(null>=ww-1e-12)))/(B+1),seed=SEED+300+size))
            for h,i in combinations(range(6),2):
                r=float(rho(z[:,h],z[:,i]));lo,hi=pc_interval(rho(z[:,h][boot],z[:,i][boot]))
                pairs.append(dict(cohort_size=size,feature=k,q_a=f'q{h+1}',q_b=f'q{i+1}',spearman=r,ci_low=lo,ci_high=hi))
    z=pd.DataFrame(rows);z['q']=z.groupby('cohort_size').p.transform(bh)
    save('kendall_concordance.csv',z);save('question_pair_spearman.csv',pairs)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stages',nargs='+',choices=['base','models','chance','subsets','concordance']);a=p.parse_args()
    for k in a.stages:
        v=time.monotonic()
        if k!='base':require()
        globals()[k](); print(k,round(time.monotonic()-v,3),flush=True)
