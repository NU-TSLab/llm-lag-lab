"""Summarize direct ablations and paired item omission effects without choosing a new model."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
from run import HERE,PREV,SCOPES,SETS,Q,FAMILIES,MODES,excluded,shorten,M
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,accuracy_score,f1_score

def metrics(y,p,ref):
    y,p,ref=map(np.ravel,(y,p,ref));m=confusion_matrix(y,p,labels=[0,1,2]);tot=m.sum(1);cols=m.sum(0);t=m[1,1];n=tot[1];k=cols[1]
    g=(p==y)&(ref!=y);h=(p!=y)&(ref==y);mid=y==1
    return dict(n=len(y),correct=int(m.trace()),accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,labels=[0,1,2],average='macro',zero_division=0),
        middle_correct=int(t),middle_n=int(n),middle_recall=t/n if n else np.nan,middle_predicted=int(k),middle_precision=t/k if k else np.nan,
        middle_f1=2*t/(n+k) if n+k else np.nan,middle_to_low=int(m[1,0]),middle_to_high=int(m[1,2]),low_to_middle=int(m[0,1]),high_to_middle=int(m[2,1]),
        gains=int(g.sum()),losses=int(h.sum()),middle_gains=int((g&mid).sum()),middle_losses=int((h&mid).sum()),cm=json.dumps(m.tolist()))

def delta(m,m0,key):return float(m[key]-m0[key])

def main():
    overall=[];people=[];removals=[];effects=[];selected=[];unit=[];contrib=[];disagree=[]
    for scope in SCOPES:
        with np.load(HERE/f'{scope}_predictions.npz') as z:
            pp=z['probabilities'];y=z['truth'];te=z['test_people'];ids=z['person_ids']
        assert pp.shape[:4]==(len(te),2,22,3)
        assert sorted(set(te.ravel()))==list(range(28));pred=pp.argmax(-1)
        with np.load(PREV/f'{scope}_results.npz') as z:raw=z['answer'];w0=z['weights'];p0=z['ref']
        for a,mode in enumerate(MODES):
            for b,fam in enumerate(FAMILIES):
                baseline=pred[:,a,0,b];r0=metrics(y,baseline,baseline)
                for k,qs in enumerate(SETS):
                    p=pred[:,a,k,b];m=metrics(y,p,baseline)
                    meta=dict(scope=scope,mode=mode,model=fam,k=len(qs),kept=shorten(qs),removed=excluded(qs))
                    assert m['correct']-r0['correct']==m['gains']-m['losses'] and m['middle_correct']-r0['middle_correct']==m['middle_gains']-m['middle_losses']
                    overall.append(dict(**meta,**m,delta_accuracy=delta(m,r0,'accuracy'),delta_middle_recall=delta(m,r0,'middle_recall')))
                    for j,name in enumerate(ids):
                        mask=te==j;mm=metrics(y[mask],p[mask],baseline[mask]);assert len(set(y[mask]))==1
                        people.append(dict(**meta,id=name,truth=int(y[mask][0]),**mm))
                    if scope=='train27_test1':
                        for i,j in enumerate(te.ravel()):
                            prob=pp[i,a,k,b,0]
                            unit.append(dict(**meta,id=ids[j],truth=int(y[i,0]),prediction=int(p[i,0]),base_prediction=int(baseline[i,0]),p_low=prob[0],p_mid=prob[1],p_high=prob[2]))
                    if len(qs)==6:continue
                    for q in Q:
                        if q in qs:continue
                        prev=tuple(sorted((*qs,q)));priorpred=pred[:,a,SETS.index(prev),b];prior=metrics(y,priorpred,priorpred);test=metrics(y,p,priorpred)
                        removals.append(dict(scope=scope,mode=mode,model=fam,step=f'{len(prev)}to{len(qs)}',q='q'+str(q+1),
                            another_removed=excluded(prev),after_omitting=excluded(qs),delta_accuracy=delta(test,prior,'accuracy'),
                            delta_middle_recall=delta(test,prior,'middle_recall'),delta_mid_false_positive=(test['low_to_middle']+test['high_to_middle'])-(prior['low_to_middle']+prior['high_to_middle']),
                            **test))
                both=np.sum(pred[:,0,1:,b]==pred[:,1,1:,b]);disagree.append(dict(scope=scope,model=fam,agreement=float(both/(21*y.size))))
        # Leave one out marginal diagnostic: dropping q removes exactly its own part in the weighted score difference.
        for b,fam in enumerate(FAMILIES):
            ww=w0[:,b];pro=raw[:,b];comp=np.where(p0[:,b,:,0]>=p0[:,b,:,2],0,2)
            gap=p0[:,b,:,1]-np.take_along_axis(p0[:,b],comp[...,None],-1)[...,0];comp_gap=pro[...,1]-np.take_along_axis(pro,comp[...,None,None],-1)[...,0];
            for q in Q:
                qs=tuple(i for i in Q if i!=q);k=SETS.index(qs);new=pp[:,0,k,b];moved=new[...,1]-np.take_along_axis(new,comp[...,None],-1)[...,0]
                derived=(gap-ww[...,q]*comp_gap[...,q])/(1-ww[...,q]);np.testing.assert_allclose(moved,derived,atol=1e-11)
                if fam!='fusion':continue
                for i,j in np.ndindex(y.shape):
                    if y[i,j]!=1:continue
                    contrib.append(dict(scope=scope,trial=i+1,id=ids[te[i,j]],omitted='q'+str(q+1),original_weight=ww[i,j,q],
                        competitor=int(comp[i,j]),item_margin=comp_gap[i,j,q],base_margin=gap[i,j],after_margin=moved[i,j],margin_change=moved[i,j]-gap[i,j],
                        original_predict=int(pred[i,0,0,b,j]),after_predict=int(pred[i,0,k,b,j])))
    full=pd.DataFrame(overall); pair=pd.DataFrame(removals)
    assert len(full)==3*2*3*22 and len(pair)==3*2*3*36
    for name,d in [('全22組合せの成績',full),('個人別の全組合せ',people),('LOPO個人別の判定と確率',unit),('設問除外の全36対応比較',pair),
                   ('中被験者の除外前後の確率差',contrib),('モデル再学習と推論のみの判定一致率',disagree)]:M.csv(HERE/(name+'.csv'),d)
    g=pair.assign(acc_up=pair.delta_accuracy>1e-12,mid_up=pair.delta_middle_recall>1e-12).groupby(['scope','mode','model','step','q'])
    ix=g.agg(comparisons=('q','size'),accuracy_improved=('acc_up','sum'),middle_improved=('mid_up','sum'),avg_accuracy_delta=('delta_accuracy','mean'),
             min_accuracy_delta=('delta_accuracy','min'),max_accuracy_delta=('delta_accuracy','max'),avg_middle_delta=('delta_middle_recall','mean'),
             min_middle_delta=('delta_middle_recall','min'),max_middle_delta=('delta_middle_recall','max')).reset_index()
    M.csv(HERE/'設問ごとの除外効果.csv',ix)
    for (scope,mode,fam,k),f in full.groupby(['scope','mode','model','k']):
        for obj,sort in [('accuracy',['accuracy','macro_f1']),('middle_recall',['middle_recall','middle_f1','accuracy']),('middle_f1',['middle_f1','accuracy'])]:
            best=f.sort_values(sort,ascending=False,kind='stable').iloc[0]
            for t in f[f[sort].eq(best[sort]).all(axis=1)].to_dict('records'):selected.append(dict(target_metric=obj,**t))
    M.csv(HERE/'事後の最高成績_指標別.csv',selected)
    n=pd.read_csv(HERE/'nested_lopo_choices.csv');nref=pd.DataFrame(unit).query('scope=="train27_test1" and mode=="fixed" and model=="fusion" and k==6').set_index('id').prediction
    nest=[]
    for (mode,size),d in n.groupby(['mode','size_policy']):
        assert len(d)==28 and d.participant.nunique()==28
        nest.append(dict(mode=mode,size_policy=size,**metrics(d.truth,d.pred,d.participant.map(nref))))
    M.csv(HERE/'学習側だけで設問を選択したLOPO.csv',nest)
    M.write_json(HERE/'summary_validation.json',dict(metrics_rows=len(full),paired_steps_rows=len(pair),all_kept_sets=22,primary_reference_same=True,
        original_answer_reweighting_identity_verified=True,model_split_count=2028,all_nested_predictions_count=len(n)))

if __name__=='__main__':main()
