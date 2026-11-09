"""Finite feature/speaker-onset/aggregation comparisons with participant-nested selection."""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,time,hashlib,importlib.util
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('legacy_for_scope',ROOT/'20261029/six_step_diagnostics/analyze.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
LABELS=list(a.m.LABELS)
FEATURES=['current','add_activity_log','add_span_log','add_both_log','replace_ratio_activity','activity_interaction','add_activity_raw']
ONSETS=['current','onset_raw','onset_removed']
BASIC_AGG=['weighted','mean','cap_033','cap_025','cap_040','raw_cap_020']
SHRINK=['shrink_q25','shrink_q50']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(x,name):pd.DataFrame(x).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def dump(x,name):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def capped(weights,cap):
    weights=np.asarray(weights,float);p=weights/weights.sum();result=np.zeros(len(p));free=np.ones(len(p),bool)
    while free.any():
        available=1-result[~free].sum();proposal=p[free]/p[free].sum()*available
        high=proposal>cap+1e-14
        ids=np.flatnonzero(free)
        if not high.any():result[ids]=proposal;break
        result[ids[high]]=cap;free[ids[high]]=False
    assert np.isclose(result.sum(),1) and result.max()<=cap+1e-12
    return result

class Experiment:
    def __init__(self):
        a.r.init();self.g=a.r.G;self.v,_=a.r.features(a.WIN);self.start=time.monotonic()
        self.ids=self.g['ids'];self.truth=dict(zip(self.ids,self.g['yt']))
        self.ix={pid:np.array(sorted(np.flatnonzero(self.g['who']==pid),key=lambda i:self.g['q'][i])) for pid in self.ids}
        assert all(list(self.g['q'][ix])==[f'q{i}' for i in range(1,7)] for ix in self.ix.values())
        self.rows=[];self.s=[];self.w=[];self.quality=[]
        sources=pd.read_csv(a.r.OUT/'source_hashes_private.csv')
        for r in sources.itertuples():
            assert sha(Path(r.path))==r.sha256
            z=np.load(ROOT/'20261107/vad_listening_audit/private'/f'recording_{r.recording:03d}.npz')
            assert str(z['sha'])==r.sha256
            raw=z['energy_unmerged'];runs=a.m.spans(raw);assert runs
            S=float(raw.sum()*.01);W=float((runs[-1][1]-runs[0][0])*.01)
            assert S>0 and S<=W+1e-10
            self.s.append(S);self.w.append(W)
            self.quality.append(dict(recording=r.recording,activity_seconds_unmerged=S,answer_span_seconds=W,duration_seconds=r.duration))
        self.s=np.asarray(self.s)[self.g['aidx']];self.w=np.asarray(self.w)[self.g['aidx']]
        self.cache={};self.tau_cache={};self.select_cache={};self.candidate_rows=[];self.fit_audit=[]
        self.answers=[];self.people=[];self.choices=[];self.fits=0
        save(self.quality,'recording_activity_and_span.csv')
    def trrows(self,train):return np.flatnonzero(np.isin(self.g['who'],train))
    def center(self,value,tr):
        v=np.asarray(value).copy()
        for q in np.unique(self.g['q']):
            ix=self.g['q']==q;v[ix]-=np.median(v[tr[self.g['q'][tr]==q]],axis=0)
        return v
    def inputs(self,train,condition):
        tr=self.trrows(train);x=a.r.prep(self.v,tr)
        if condition=='onset_removed':return x[:,1:]
        if condition=='onset_raw':
            x[:,0]=self.center(self.v[self.g['aidx'],0],tr);return x
        if condition=='current':return x
        slog=self.center(np.log1p(self.s),tr);wlog=self.center(np.log1p(self.w),tr)
        if condition=='add_activity_log':return np.c_[x,slog]
        if condition=='add_span_log':return np.c_[x,wlog]
        if condition=='add_both_log':return np.c_[x,slog,wlog]
        if condition=='replace_ratio_activity':return np.c_[x[:,:2],slog]
        if condition=='add_activity_raw':return np.c_[x,self.center(self.s,tr)]
        if condition=='activity_interaction':
            pair=np.c_[x[:,2],slog];scaled=RobustScaler().fit(pair[tr]).transform(pair)
            return np.c_[x,slog,scaled[:,0]*scaled[:,1]]
        raise ValueError(condition)
    def predict(self,train,condition,mode):
        train=tuple(sorted(train));condition='current' if mode=='text' else condition;key=(train,condition,mode)
        if key in self.cache:return self.cache[key]
        tr=self.trrows(train)
        x=self.g['text'] if mode=='text' else self.inputs(train,condition)
        if mode=='fusion':x=np.c_[self.g['text'],x]
        assert np.isfinite(x).all()
        clf=a.m.classifier().fit(x[tr],self.g['y'][tr]);p=a.m.probabilities(clf,x)
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
        lr=clf.named_steps['logisticregression'];assert int(lr.n_iter_.max())<3000
        self.cache[key]=p;self.fits+=1
        self.fit_audit.append(dict(fit=self.fits,train_people=';'.join(train),n_train_people=len(train),
            condition=condition,mode=mode,n_input_features=x.shape[1],n_iter=int(lr.n_iter_.max())))
        if self.fits%500==0:print(f'fits {self.fits}, elapsed {time.monotonic()-self.start:.1f}s',flush=True)
        return p
    def tau(self,train,quantile):
        key=(tuple(sorted(train)),quantile)
        if key not in self.tau_cache:
            tr=self.trrows(train);self.tau_cache[key]=np.array([max(.01,float(np.quantile(self.s[tr[self.g['q'][tr]==q]],quantile))) for q in [f'q{i}' for i in range(1,7)]])
        return self.tau_cache[key]
    def aggregate(self,p,method,train,pid,ptext=None):
        p=p.copy();g=None
        if method in SHRINK:
            assert ptext is not None
            tau=self.tau(train,.25 if method=='shrink_q25' else .5);s=self.s[self.ix[pid]];g=s/(s+tau)
            p=ptext+g[:,None]*(p-ptext)
        q=np.sort(p,axis=1);raw=np.maximum(q[:,-1]-q[:,-2],.05)
        if method=='mean':w=np.ones(6)/6
        elif method.startswith('cap_'):w=capped(raw,{'cap_033':1/3,'cap_025':.25,'cap_040':.4}[method])
        elif method=='raw_cap_020':w=np.minimum(raw,.2);w/=w.sum()
        else:w=raw/raw.sum()
        out=np.average(p,axis=0,weights=w);out/=out.sum()
        assert np.isfinite(out).all() and np.isclose(out.sum(),1)
        return out,w,p,g
    def one(self,train,pid,condition,mode,agg):
        assert pid not in train
        pp=self.predict(train,condition,mode)[self.ix[pid]]
        text=self.predict(train,'current','text')[self.ix[pid]] if agg in SHRINK else None
        return self.aggregate(pp,agg,train,pid,text)
    def record(self,train,test,stage,condition,mode,agg,ev,selected=False):
        assert not set(train)&set(test)
        for pid in test:
            p,w,answer,g=self.one(train,pid,condition,mode,agg)
            row=dict(stage=stage,condition=condition,mode=mode,aggregation=agg,evaluation=ev,participant_id=pid,
                cohort=self.g['d'].iloc[self.ix[pid][0]].cohort,truth=self.truth[pid],predicted=LABELS[p.argmax()],
                p_low=p[0],p_mid=p[1],p_high=p[2],max_answer_weight=float(w.max()),effective_answers=float(1/(w@w)),selected_on_training_only=selected)
            self.people.append(row)
            for j,k in enumerate(self.ix[pid]):
                self.answers.append(dict(stage=stage,condition=condition,mode=mode,aggregation=agg,evaluation=ev,
                    participant_id=pid,question_id=self.g['q'][k],truth=self.truth[pid],p_low=answer[j,0],p_mid=answer[j,1],p_high=answer[j,2],
                    answer_weight=float(w[j]),activity_seconds=float(self.s[k]),answer_span_seconds=float(self.w[k]),
                    audio_change_retained=float(g[j]) if g is not None else np.nan))
    def choose(self,train,stage,mode):
        train=tuple(sorted(train));key=(train,stage,mode)
        if key in self.select_cache:return self.select_cache[key]
        candidates=FEATURES if stage=='features' else ONSETS if stage=='onset' else BASIC_AGG+(SHRINK if mode=='fusion' else [])
        scored=[]
        for order,candidate in enumerate(candidates):
            condition=candidate if stage!='aggregation' else 'current';agg=candidate if stage=='aggregation' else 'weighted'
            pred=[]
            for pid in train:
                inner=[p for p in train if p!=pid];p,*_=self.one(inner,pid,condition,mode,agg);pred.append(LABELS[p.argmax()])
            mm=a.metrics([self.truth[p] for p in train],pred)
            self.candidate_rows.append(dict(stage=stage,mode=mode,train_people=';'.join(train),candidate=candidate,**mm))
            scored.append((mm['accuracy'],mm['macro_f1'],-order,candidate))
        chosen=max(scored)[-1];self.select_cache[key]=chosen;return chosen
    def execute(self):
        # Fixed candidate evaluation, all one-factor comparisons against the same current model.
        for ev,tr,te,groups in self.g['folds']:
            train=sorted(set(self.g['who'][tr]));test=sorted(set(self.g['who'][te]))
            self.record(train,test,'reference','current','text','weighted',ev)
            for c in FEATURES:
                for mode in ['audio','fusion']:self.record(train,test,'features_fixed',c,mode,'weighted',ev)
            for c in ONSETS[1:]:
                for mode in ['audio','fusion']:self.record(train,test,'onset_fixed',c,mode,'weighted',ev)
            for mode in ['text','audio','fusion']:
                for agg in BASIC_AGG+(SHRINK if mode=='fusion' else []):self.record(train,test,'aggregation_fixed','current',mode,agg,ev)
        print(f'fixed comparisons complete; fits={self.fits}',flush=True)
        # Nested candidate choice; no outer test labels used to choose feature/aggregation.
        for fold,(ev,tr,te,groups) in enumerate(self.g['folds']):
            train=sorted(set(self.g['who'][tr]));test=sorted(set(self.g['who'][te]))
            for stage in ['features','onset','aggregation']:
                modes=['text','audio','fusion'] if stage=='aggregation' else ['audio','fusion']
                for mode in modes:
                    chosen=self.choose(train,stage,mode)
                    condition=chosen if stage!='aggregation' else 'current';agg=chosen if stage=='aggregation' else 'weighted'
                    self.record(train,test,stage+'_nested',condition,mode,agg,ev,True)
                    self.choices.append(dict(stage=stage,mode=mode,evaluation=ev,held_out_people=';'.join(test),chosen=chosen,n_train_people=len(train)))
            if (fold+1)%5==0:print(f'nested folds {fold+1}/{len(self.g["folds"])}, fits {self.fits}',flush=True)
        self.finalize()
    def finalize(self):
        p=pd.DataFrame(self.people);ans=pd.DataFrame(self.answers);metrics=[]
        # Collapse actual per-fold choices into one nested-procedure score, not per-choice subsets.
        p['method']=np.where(p.selected_on_training_only,p.stage,p.condition+'|'+p.aggregation)
        for keys,g in p.groupby(['stage','method','mode','evaluation']):
            metrics.append(dict(zip(['stage','method','mode','evaluation'],keys),**a.metrics(g.truth,g.predicted)))
            if keys[-1]=='all28_LOPO':
                for cohort,z in g.groupby('cohort'):metrics.append(dict(zip(['stage','method','mode','evaluation'],keys[:-1]+('all28_subgroup_'+cohort,)),**a.metrics(z.truth,z.predicted)))
        metric=pd.DataFrame(metrics);save(p,'participant_predictions.csv');save(ans,'answer_probabilities_and_weights.csv');save(metric,'metrics.csv')
        save(self.candidate_rows,'inner_candidate_scores.csv');save(self.choices,'selected_candidates.csv');save(self.fit_audit,'fit_audit.csv')
        changes=[]
        for ev in a.r.EVALS:
            reference=p[(p.stage=='reference')&(p.evaluation==ev)].set_index('participant_id')
            for keys,g in p[(p.evaluation==ev)&(p['mode']=='fusion')].groupby(['stage','method']):
                z=g.set_index('participant_id').reindex(reference.index)
                for pid,r in z.iterrows():
                    before=reference.loc[pid];changes.append(dict(stage=keys[0],method=keys[1],evaluation=ev,participant_id=pid,truth=r.truth,text=before.predicted,fusion=r.predicted,
                        improved=bool(before.predicted!=r.truth and r.predicted==r.truth),worsened=bool(before.predicted==r.truth and r.predicted!=r.truth)))
        save(changes,'fusion_changes_vs_fixed_text.csv')
        expected={'old20_LOPO':dict(text=9,audio=17,fusion=17),'all28_LOPO':dict(text=14,audio=22,fusion=23),'old20_to_new8':dict(text=6,audio=3,fusion=4)}
        for ev,modes in expected.items():
            for mode,n in modes.items():
                stage='reference' if mode=='text' else 'features_fixed';condition='current|weighted'
                mm=metric[(metric.stage==stage)&(metric.method==condition)&(metric['mode']==mode)&(metric.evaluation==ev)]
                assert mm.correct.item()==n,(ev,mode,mm.correct.tolist())
        assert ans.groupby(['stage','evaluation','mode','participant_id','condition','aggregation']).size().eq(6).all()
        pd.DataFrame(changes).groupby(['stage','method','evaluation'])[['improved','worsened']].sum().reset_index().to_csv(OUT/'rescue_harm_summary.csv',index=False,encoding='utf-8-sig')
        # Fair aggregation-selected text vs aggregation-selected fusion.
        fair=[]
        for ev,g in p[p.stage=='aggregation_nested'].groupby('evaluation'):
            t=g[g['mode']=='text'].set_index('participant_id');f=g[g['mode']=='fusion'].set_index('participant_id').reindex(t.index)
            fair.append(dict(evaluation=ev,text_correct=int((t.predicted==t.truth).sum()),fusion_correct=int((f.predicted==f.truth).sum()),
                rescued=int(((t.predicted!=t.truth)&(f.predicted==f.truth)).sum()),harmed=int(((t.predicted==t.truth)&(f.predicted!=f.truth)).sum())))
        save(fair,'fair_nested_aggregation_comparison.csv')
        sources=pd.read_csv(a.r.OUT/'source_hashes_private.csv')
        for r in sources.itertuples():assert sha(Path(r.path))==r.sha256
        dump(dict(original_counts_reproduced=True,source_audio_hashes_verified=196,answer_recordings=168,participants=28,
            fits=self.fits,all_models_converged=True,outer_test_labels_used_for_choice=False,all_prediction_groups_six_answers=True,
            parameters_unchanged=True,original_models_overwritten=False,manual_annotations_added=False,
            independent_final_test=False,elapsed_seconds=round(time.monotonic()-self.start,2),
            script_sha256=sha(Path(__file__)),plan_sha256=sha(OUT/'実施計画.md')),'validation.json')
        print(metric[(metric.evaluation.isin(a.r.EVALS))&(metric['mode']=='fusion')][['stage','method','evaluation','correct','n','macro_f1','middle_recall']].to_string(index=False))

def self_test():
    for values in [[1]*6,[.99,.05,.05,.05,.05,.05],[.05,.99,.05,.4,.2,.05]]:
        for cap in [1/3,.25,.4]:
            w=capped(values,cap);assert np.isclose(w.sum(),1) and w.max()<=cap+1e-12
    print('normalized weight cap tests passed',flush=True)
if __name__=='__main__':self_test();Experiment().execute()
