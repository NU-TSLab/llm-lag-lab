from pathlib import Path
import argparse,itertools,json,math,os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from scipy.optimize import linprog
HERE=Path(__file__).resolve().parent
SCOPES=('train27_test1','train25_test3','train22_test6')
CONDITIONS={'conf':'確信度加重','uniform':'均等平均'}
TERMS=['sentence','vocabulary','onset','continuous','intercept']

def out(folder,name,rows):
    with (folder/name).open('x',encoding='utf-8-sig',newline='') as f:pd.DataFrame(rows).to_csv(f,index=False)

def metric(y,p,ref,te):
    y=y.ravel();p=p.ravel();peers=te.ravel();base=ref.ravel();cm=np.bincount(3*y.astype(int)+p,minlength=9).reshape(3,3)
    def ratio(a,b):return a/b if b else np.nan
    recalls=np.divide(np.diag(cm),cm.sum(1),out=np.zeros(3),where=cm.sum(1)>0)
    f1=np.divide(2*np.diag(cm),cm.sum(1)+cm.sum(0),out=np.zeros(3),where=(cm.sum(1)+cm.sum(0))>0)
    gain=(base!=y)&(p==y);loss=(base==y)&(p!=y);mid=y==1;right=(p==1)&mid
    mid_cases=np.bincount(peers[mid],minlength=28);mid_hits=np.bincount(peers[right],minlength=28)
    return dict(n=len(y),cm=json.dumps(cm.tolist()),correct=int(cm.trace()),acc=cm.trace()/len(y),macro_f1=f1.mean(),low_recall=recalls[0],
                mid_recall=ratio(cm[1,1],cm[1,:].sum()),mid_precision=ratio(cm[1,1],cm[:,1].sum()),mid_predicted=int(cm[:,1].sum()),
                high_recall=recalls[2],mid_n=int(mid.sum()),mid_correct=int(right.sum()),mid_to_low=int(cm[1,0]),mid_to_high=int(cm[1,2]),
                false_mid_low=int(cm[0,1]),false_mid_high=int(cm[2,1]),gained=int(gain.sum()),lost=int(loss.sum()),
                mid_gained=int((gain&mid).sum()),mid_lost=int((loss&mid).sum()),mid_person_weighted_recall=float(np.mean(mid_hits[mid_cases>0]/mid_cases[mid_cases>0])) if mid.any() else np.nan)

def person_metrics(y,p,ref,te,ids):
    return [dict(participant_id=pid,**metric(y[te==i],p[te==i],ref[te==i],te[te==i])) for i,pid in enumerate(ids)]

def best_margin(prob):
    # Maximum attainable min(p_middle-p_low, p_middle-p_high) over a simplex.
    # With two inequalities, its optimum is attained on a vertex or an edge crossing.
    differences=prob[:,1,None]-prob[:,[0,2]];a=differences[:,0];b=differences[:,1]
    best=float(np.minimum(a,b).max()); v=a-b
    for j,k in itertools.combinations(range(len(v)),2):
        if v[j]*v[k]<0:
            w=v[k]/(v[k]-v[j]);best=max(best,float(a[j]*w+a[k]*(1-w)))
    return best

def lp_margin(p):
    d=(p[:,1,None]-p[:,[0,2]]).T
    a=np.column_stack([-d,np.ones(2)]);eq=np.array([[1]*6+[0]])
    r=linprog(c=[0]*6+[-1],A_ub=a,b_ub=[0,0],A_eq=eq,b_eq=[1],bounds=[(0,1)]*6+[(None,None)],method='highs')
    assert r.success
    return r.x[-1]

def diagnostics(folder):
    sums=[];people=[];oracles=[];answers=[];descrip=[];group_effect=[];change=[];meas=[];matches=0
    for scope in SCOPES:
        with np.load(HERE/f'{scope}_results.npz') as z:z={k:z[k] for k in z.files}
        pp=z['pred_all'].argmax(-1);refs=z['ref'].argmax(-1);te=z['test_people'];ids=list(z['person_ids']);truth=z['truth'];raw=z['answer'];weights=z['weights'];neutral=z['neutral'];deltas=z['deltas']
        for k,scheme in enumerate(z['schemes']):
            y=truth[:,k];ref=pp[:,k,0,0]
            for j,c in enumerate(z['configs']):
                for h,mode in enumerate(CONDITIONS):
                    base=dict(scope=scope,scheme=scheme,config=c,aggregation=mode)
                    p=pp[:,k,j,h];sums.append(dict(**base,**metric(y,p,ref,te)))
                    if k==0:
                        people.extend([dict(**base,**v) for v in person_metrics(y,p,ref,te,ids)])
        y=truth[:,0];ref=refs[:,2];q0=z['pred_all'][:,0,0,0];au=z['ref'][:,1];up=pp[:,0,0,1]
        np.testing.assert_array_equal(ref,pp[:,0,0,0]);np.testing.assert_allclose(raw[:,2].mean(-2),z['pred_all'][:,0,0,1],atol=1e-12)
        np.testing.assert_allclose(np.einsum('fbqc,fbq->fbc',raw[:,2],weights[:,2]),q0,atol=1e-12)
        for name,p in [('text',refs[:,0]),('audio',refs[:,1]),('fusion',ref)]:group_effect.append(dict(scope=scope,diagnostic=name,weights='original',**metric(y,p,ref,te)))
        for j,key in enumerate(z['groups']):
            for h,wmode in enumerate(['keep','recalculate']):
                qp=neutral[:,j,h];present=qp.argmax(-1)
                group_effect.append(dict(scope=scope,diagnostic='neutral_'+key,weights=wmode,**metric(y,present,ref,te)))
        for f,t in np.ndindex(y.shape):
            p=int(te[f,t]);pid=ids[p]; answer=raw[f,2,t];label=int(y[f,t]);high_present=bool(z['train_support'][f,0,2]);s=int(ref[f,t]);u=int(up[f,t]);a=int(refs[f,1,t]);tpr=int(refs[f,0,t]);
            q=z['pred_all'][f,0];common=dict(scope=scope,trial=f+1,id=pid,truth=label,high_present=high_present)
            d=z['answer_values'][f,t]-z['baseline'][f,t];den=np.abs(z['baseline'][f,t])+z['floor'][f]
            for j,c in enumerate(z['configs']):
                if scope==SCOPES[0] or (label==1 and c in ('rel/rel','raw/raw','diff/diff')):
                    pred=int(pp[f,0,j,0,t]);m=q[j,0,t,1]-max(q[j,0,t,[0,2]])
                    meas.append(dict(**common,config=c,pred=pred,mid_margin=m,mean_onset_answer=z['answer_values'][f,t,:,0].mean(),mean_run_answer=z['answer_values'][f,t,:,1].mean(),
                        baseline_onset=z['baseline'][f,t,0,0],baseline_run=z['baseline'][f,t,0,1],denominator_onset=den[0,0],denominator_run=den[0,1],
                        mean_scaled_onset=z['standard'][f,['rel','raw','diff'].index(c.split('/')[0]),t,:,0].mean(),
                        mean_scaled_run=z['standard'][f,['rel','raw','diff'].index(c.split('/')[1]),t,:,1].mean()))
            change.append(dict(**common,ref=s,text=tpr,audio=a,uniform=u,raw=int(pp[f,0,4,0,t]),diff=int(pp[f,0,8,0,t])))
            if label!=1:continue
            oracle=best_margin(answer)
            if matches<60 or scope==SCOPES[0]:assert abs(oracle-lp_margin(answer))<1e-8;matches+=1
            assert oracle+1e-10>=q0[f,t,1]-max(q0[f,t,[0,2]])
            lower=(answer[:,1]<answer[:,0]).all();higher=(answer[:,1]<answer[:,2]).all()
            assert not((lower or higher) and oracle>1e-10)
            oracles.append(dict(**common,conf_prediction=s,uniform_prediction=u,oracle_margin=oracle,strictly_feasible=oracle>1e-10,
                                tie_possible=abs(oracle)<=1e-10,all_answers_below_low=lower,all_answers_below_high=higher))
            # Side to compare is selected by the relevant model's error; controls are reported separately.
            contrast=s if s!=1 else (a if a!=1 else (0 if q0[f,t,0]>=q0[f,t,2] else 2));cl=[0,2].index(contrast)
            cat=('audio_correct_fusion_wrong' if a==1 and s!=1 else 'audio_wrong_fusion_correct' if a!=1 and s==1 else 'both_correct' if a==s==1 else 'both_wrong')
            dl=deltas[f,t,:,cl];qmax=int(weights[f,2,t].argmax());rnp=neutral[f,4,:,t];wp=weights[f,2,t]
            margin=lambda z:float(z[1]-z[contrast])
            descrip.append(dict(**common,case=cat,competitor=contrast,audio_predict=a,fusion_predict=s,uniform_predict=u,
               text_predict=tpr,**{col:float(v) for col,v in zip(TERMS,(dl*wp[:,None]).sum(0))},num_responses_preferring_middle=int((answer[:,1]>=answer.max(1)).sum()),
               max_weight_question=qmax+1,max_weight=float(wp[qmax]),margin=margin(q0[f,t]),audio_margin=margin(au[f,t]),
               neutral_text_same_weights_margin=margin(rnp[0]),neutral_text_recat_margin=margin(rnp[1]),
               neutral_text_same_weights_predict=int(rnp[0].argmax()),neutral_text_recat_predict=int(rnp[1].argmax())))
            if scope==SCOPES[0] or pid in ('P009','P021'):
                for j in range(6):
                    dct=dict(**common,question=j+1,w=float(wp[j]),competitor=contrast,
                             raw_onset=z['answer_values'][f,t,j,0],baseline_onset=z['baseline'][f,t,j,0],raw_duration=z['answer_values'][f,t,j,1],baseline_duration=z['baseline'][f,t,j,1]);
                    for i,name in enumerate(['text','audio','fusion']):dct.update({name+'_'+s:float(v) for s,v in zip(['low','mid','high'],raw[f,i,t,j])})
                    for k,name in enumerate(['mid_low','mid_high']):dct.update({name+'_'+n:float(v) for n,v in zip(TERMS,deltas[f,t,j,k])})
                    answers.append(dct)
    for name,row in [('metrics_all',sums),('person_all',people),('neutralization_metrics',group_effect),('weights_oracle',oracles),
                     ('middle_trial_diagnostics',descrip),('middle_answer_details',answers),('correction_measurements',meas),('paired_event_predictions',change)]:out(folder,name+'.csv',row)
    o=pd.DataFrame(oracles);g=o.assign(impossible=o.oracle_margin< -1e-10,incorrect=o.conf_prediction!=1).groupby(['scope','id'])
    out(folder,'weights_oracle_summary.csv',g.agg(N=('strictly_feasible','size'),correct=('incorrect',lambda a:(~a).sum()),strict_possible=('strictly_feasible','sum'),
            impossible=('impossible','sum'),always_under_low=('all_answers_below_low','sum'),always_under_high=('all_answers_below_high','sum')).reset_index())
    D=pd.DataFrame(descrip);D=D[D.id.isin(['P009','P021'])].copy();D['neutral_recovery']=D.neutral_text_same_weights_predict.eq(1)
    D['neutral_recovery_recalc']=D.neutral_text_recat_predict.eq(1);D['uniform_correct']=D.uniform_predict.eq(1);D['neutral_margin_shift']=D.neutral_text_same_weights_margin-D.margin
    summary=D.groupby(['scope','id','case','competitor','high_present']).agg(N=('id','size'),text_term_sentence=('sentence','mean'),text_term_vocabulary=('vocabulary','mean'),
       onset=('onset','mean'),continuous=('continuous','mean'),intercept=('intercept','mean'),margin=('margin','mean'),audio_margin=('audio_margin','mean'),
       neutral_margin_shift=('neutral_margin_shift','mean'),neutral_mid_fixed=('neutral_recovery','sum'),neutral_mid_recalc=('neutral_recovery_recalc','sum'),
       uniform_mid=('uniform_correct','sum'),avg_max_weight=('max_weight','mean')).reset_index();out(folder,'focus_cases.csv',summary)
    (folder/'diagnostic_checks.json').write_text(json.dumps(dict(oracle_direct_linprog_agreement_cases=matches,raw_probabilities_aggregate_verified=True)),encoding='utf-8')

def exhaustive(folder,require_complete):
    allrows=[];peers=[];status=[]
    for n,scope in zip([1,3,6],SCOPES):
        files=sorted((HERE/f'exhaustive_test{n}').glob('*.npz'))
        if not files:continue
        te=[];truth=[];p=[]
        for f in files:
            with np.load(f) as a:te.append(a['test_people']);truth.append(a['truth']);p.append(a['pred'])
        t=np.concatenate(te);y=np.concatenate(truth);P=np.concatenate(p)
        complete=len(t)==math.comb(28,n)
        if require_complete:assert complete,(n,len(t))
        if not complete:continue
        ref=np.load(HERE/f'{scope}_results.npz');ids=ref['person_ids']
        lookup={tuple(v):j for j,v in enumerate(t)};assert len(lookup)==len(t) and len(t)==math.comb(28,n)
        idx=[lookup[tuple(sorted(v))] for v in ref['test_people']];order=np.argsort(ref['test_people'],axis=1)
        np.testing.assert_array_equal(P[idx],np.take_along_axis(ref['pred_all'].argmax(-1),order[:,None,None,None,:],axis=-1));np.testing.assert_array_equal(y[idx],np.take_along_axis(ref['truth'],order[:,None,:],axis=-1))
        status.append(dict(scope=scope,folds=len(t),same_predictions_on_original_sample=True))
        for k,scheme in enumerate(ref['schemes']):
            for j,c in enumerate(ref['configs']):
                for m,agg in enumerate(CONDITIONS):
                    p=P[:,k,j,m];base=P[:,k,0,0];score=metric(y[:,k],p,base,t)
                    allrows.append(dict(scope=scope,folds=len(t),scheme=scheme,config=c,aggregation=agg,**score))
                    if k==0:peers.extend([dict(scope=scope,folds=len(t),scheme=scheme,config=c,aggregation=agg,**r) for r in person_metrics(y[:,k],p,base,t,ids)])
    out(folder,'exhaustive_metrics.csv',allrows);out(folder,'exhaustive_person_metrics.csv',peers)
    (folder/'exhaustive_checks.json').write_text(json.dumps(status),encoding='utf-8')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['primary','exhaustive']);ap.add_argument('--require-complete',action='store_true');args=ap.parse_args()
    folder=HERE/('exhaustive_final_tables' if args.mode=='exhaustive' and args.require_complete else args.mode+'_tables');folder.mkdir(exist_ok=True)
    if any(folder.iterdir()):raise FileExistsError(f'Nonempty output directory: {folder}')
    if args.mode=='primary':diagnostics(folder)
    else:exhaustive(folder,args.require_complete)
