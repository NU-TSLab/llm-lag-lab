"""Trace frozen multinomial LR margins, then test speaker-independent audio gates."""
import itertools, json, warnings
from collections import Counter
from pathlib import Path
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from run import HERE, ROOT, SOURCE, AUDIT, Data, np, pd, ex, measure, sha, write

LABELS=np.array(['低','中','高'])
P=['p_low','p_mid','p_high']
FEATURES=['sentence_difficulty','vocabulary_difficulty','onset_relative','continuous_relative','ratio_relative']
CASES={('P002','q1'):'中',('P002','q2'):'低',('P002','q3'):'低',('P002','q4'):'中',('P002','q5'):'低',('P002','q6'):'低',
       ('P012','q2'):'低',('P022','q3'):'低',('P022','q4'):'低'}
FOCUS=[('P002','q6'),('P012','q2'),('P022','q3'),('P022','q4')]


def specs():
    conditions={'fusion_baseline':None}
    # Coarse absolute durations are in seconds of detected activity, not recording length.
    # Text/fusion disagreement and a short almost-uninterrupted interval must both hold.
    for sec in (1.,2.,3.):
        for operation in ['fallback','half_blend','neutral_ratio']:
            name=f'brief_nopause_{sec:g}s_{operation}'
            conditions[name]=(sec,.95,True,operation)
    # Keep one-factor controls comparing the 1s fallback with individual gates removed.
    conditions.update(brief_only_1s_fallback=(1.,0.,True,'fallback'),
                      nopause_only_fallback=(np.inf,.95,True,'fallback'),
                      conflict_only_fallback=(np.inf,0.,True,'fallback'),
                      brief_nopause_1s_no_conflict_fallback=(1.,.95,False,'fallback'))
    return conditions


def pooled(p,w=None):
    a=p.reshape((-1,6,3))
    if w is None:
        s=np.sort(a,axis=2);w0=np.maximum(s[:,:,-1]-s[:,:,-2],.05);w0/=w0.sum(1,keepdims=True)
    else:w0=w.reshape(-1,6)
    return np.einsum('iq,iqc->ic',w0,a),w0


class Experiment:
    def __init__(self):
        self.d=Data();d=self.d
        self.conditions=specs();self.names=list(self.conditions)
        inv=pd.read_csv(HERE/'tables/audio_inventory.csv').set_index('recording').loc[d.map.answer]
        assert np.array_equal(inv.participant_id.to_numpy(),d.x.participant_id.to_numpy())
        assert np.array_equal(inv.question_id.to_numpy(),d.x.question_id.to_numpy())
        assert np.isfinite(inv.vad_active_s).all()
        self.activity=inv.vad_active_s.to_numpy();self.duration=inv.duration_s.to_numpy()
        self.feature_cache={};self.fits=0

    def model(self,tr,xx):
        d=self.d;y=d.coarse[d.who[tr]];cc=np.bincount(y,minlength=3)
        assert (cc>0).all()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            lr=ex.classifier(.1,None).fit(xx[tr],y,sample_weight=len(tr)/(3*cc[y]))
        assert not any(issubclass(z.category,ConvergenceWarning) for z in caught)
        self.fits+=1
        assert np.array_equal(lr.classes_,[0,1,2])
        return lr

    def rows(self,people):return np.concatenate([self.d.person_rows[i] for i in people])

    def predict(self,train,test,detail=False):
        assert not set(train)&set(test)
        d=self.d;train=tuple(sorted(train));test=tuple(test);ix=self.rows(test)
        if train in self.feature_cache:
            fx,text,fus=self.feature_cache[train]
        else:
            tr=d.rows(train);fx=d.features('fusion',tr);text=self.model(tr,fx[:,:2]);fus=self.model(tr,fx)
            d.fit_cache.clear();self.feature_cache[train]=(fx,text,fus)
        x=fx[ix];pf=fus.predict_proba(x);pt=text.predict_proba(x[:,:2]);raw=d.raw[ix];duration=self.duration[ix];activity=self.activity[ix]
        logits=fus.decision_function(x)
        pn=softmax(logits-x[:,4,None]*fus.coef_[:,4][None,:],axis=1)
        conflict=(pf.argmax(1)==2)&(pt.argmax(1)!=2)
        pp,wf=pooled(pf);wref=wf.ravel();output={};changed={};allp={};fixed={}
        for name,rule in self.conditions.items():
            m=np.zeros(len(ix),bool);use=pf.copy()
            if rule is not None:
                sec,ratio,require,operation=rule
                m=(activity<=sec+1e-12)&(raw[:,2]>=ratio-1e-12)
                if require:m&=conflict
                if operation=='fallback':use[m]=pt[m]
                elif operation=='half_blend':use[m]=(pt[m]+pf[m])*.5
                else:use[m]=pn[m]
            output[name]=pooled(use)[0];fixed[name]=pooled(use,wref)[0];changed[name]=m;allp[name]=use
        if detail:
            tr=d.rows(train);pa=self.model(tr,fx[:,2:]).predict_proba(x[:,2:]);
            return output,fixed,changed,allp,dict(ix=ix,pf=pf,pt=pt,pa=pa,wf=wref,x=x,coef=fus.coef_,bias=fus.intercept_,logits=logits,
                         duration=duration,activity=activity,raw=raw,conflict=conflict)
        return output


def stat(y,p):
    rr=measure(y,p);midprec=((y==1)&(p==1)).sum()/max(1,int(sum(p==1)))
    return dict(**rr,middle_correct=int(((y==1)&(p==1)).sum()),middle_precision=float(midprec),paper_middle=int(sum(y==1)))


def choose(y,results,names):
    base=stat(y,results[names[0]])
    ms={k:stat(y,results[k]) for k in names}
    def eligible(v):
        return (v['correct']>=base['correct'] and v['middle_correct']>=base['middle_correct'] and
                v['middle_precision']>=base['middle_precision']-1e-12 and
                (v['correct']>base['correct'] or v['middle_correct']>base['middle_correct']))
    ok=[k for k in names[1:] if eligible(ms[k])]
    winner=max(ok,key=lambda k:(ms[k]['correct'],ms[k]['middle_correct'],ms[k]['macro_f1'],-names.index(k))) if ok else names[0]
    return winner,ms


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    locked=[HERE/'tables/answer_predictions.csv',HERE/'tables/audio_inventory.csv',SOURCE/'energy_cache.npz',SOURCE/'input_snapshot.csv',AUDIT/'score_regression/official_scores.csv']
    hashes={p:sha(p) for p in locked};raw_saved=pd.read_csv(locked[0]).set_index(['scope','model','participant_id','question_id'])
    e=Experiment();d=e.d;names=e.names;predictors=names+['selected_train_only','text_reference'];folds=[];rows=[];answer_rows=[];traces=[];gates=[];selection=[];maxerr=0.
    cohort_specs=[('lopo',d.splits('all28')),('old20_new8',d.splits('old20_to_new8'))]
    for scope,splits in cohort_specs:
        for f,(tr0,te) in enumerate(splits,1):
            tr=tuple(int(x) for x in tr0);te=tuple(int(x) for x in te)
            inner={k:[] for k in names}
            for i in tr:
                qq=e.predict(tuple(j for j in tr if j!=i),(i,))
                for k in names:inner[k].append(int(qq[k][0].argmax()))
            winner,metrics=choose(d.coarse[list(tr)],{k:np.asarray(v) for k,v in inner.items()},names)
            for k,v in metrics.items():selection.append(dict(scope=scope,fold=f,rule=k,chosen=k==winner,train_subjects=len(tr),**v))
            outp,fixed,change,allp,detail=e.predict(tr,te,detail=True)
            ux=detail['ix'];pt,pa,pf=[detail[z] for z in ('pt','pa','pf')]
            outp['selected_train_only']=outp[winner];fixed['selected_train_only']=fixed[winner];change['selected_train_only']=change[winner]
            outp['text_reference']=pooled(pt)[0];fixed['text_reference']=pooled(pt,detail['wf'])[0];change['text_reference']=np.ones(len(ux),bool)
            for k in predictors:
                for j,i in enumerate(te):
                    v=outp[k][j];z=fixed[k][j];rows.append(dict(scope=scope,fold=f,rule=k,participant_id=d.ids[i],true=int(d.coarse[i]),
                        applied_rule=winner if k=='selected_train_only' else k,pred=int(v.argmax()),fixed_original_weights_pred=int(z.argmax()),
                        affected_answers=int(change[k][j*6:(j+1)*6].sum()),**dict(zip(P,v))))
            for j,r in enumerate(ux):
                pid=d.ids[d.who[r]];qid=d.x.question_id[r];oral=CASES.get((pid,qid),'未確認');truth=int(d.coarse[d.who[r]])
                ident=dict(scope=scope,participant_id=pid,question_id=qid,paper_label=LABELS[truth],manual_oral_grade=oral)
                for k,v in [('text',pt),('audio',pa),('fusion',pf)]:
                    old=raw_saved.loc[(scope,k,pid,qid),P].to_numpy(float)
                    maxerr=max(maxerr,float(abs(old-v[j]).max()));assert v[j].argmax()==old.argmax()
                    answer_rows.append(dict(**ident,model=k,answer_prediction=LABELS[v[j].argmax()],**dict(zip(P,v[j]))))
                if (pid,qid) in FOCUS:
                    # Positive sign means the feature moves high above the chosen reference class.
                    for ref in sorted({truth,0,1}):
                        x=detail['x'][j];beta=detail['coef'][2]-detail['coef'][ref];b0=float(detail['bias'][2]-detail['bias'][ref]);v=x*beta
                        gap=float(detail['logits'][j,2]-detail['logits'][j,ref]);assert np.isclose(gap,b0+v.sum())
                        counter={}
                        for u,col in enumerate(FEATURES[2:],2):
                            n=softmax(detail['logits'][j]-x[u]*detail['coef'][:,u]);counter[f'zero_{col}_p_high']=n[2]
                            counter[f'zero_{col}_prediction']=LABELS[n.argmax()]
                        traces.append(dict(**ident,reference_label=LABELS[ref],is_paper_reference=(ref==truth),
                            activity_s=detail['activity'][j],recording_s=detail['duration'][j],raw_internal_ratio=detail['raw'][j,2],
                            fusion_p_high=pf[j,2],fusion_weight=detail['wf'][j],
                            high_logit_gap=gap,bias=b0,**dict(zip(FEATURES,v)),audio_sum=float(v[2:].sum()),**counter))
                for k in names[1:]:
                    gates.append(dict(**ident,rule=k,applied=bool(change[k][j]),
                        activity_s=detail['activity'][j],internal_ratio=detail['raw'][j,2],conflict_high=bool(detail['conflict'][j]),
                        fusion_p_high=pf[j,2],new_p_high=allp[k][j,2],old=LABELS[pf[j].argmax()],new=LABELS[allp[k][j].argmax()]))
            folds.append(dict(scope=scope,fold=f,test_people=';'.join(d.ids[i] for i in te),training_people=';'.join(d.ids[i] for i in tr),selected_rule=winner))
    assert maxerr<1e-12 and all(sha(p)==h for p,h in hashes.items())
    result=pd.DataFrame(rows);agg=[]
    for (scope,k),g in result.groupby(['scope','rule'],sort=False):
        base=result[(result.scope==scope)&(result.rule==names[0])].set_index('participant_id').loc[g.participant_id]
        y=g.true.to_numpy();p=g.pred.to_numpy();z=base.pred.to_numpy();ix=(y==p);ref=(y==z)
        agg.append(dict(scope=scope,rule=k,n_affected_answers=int(g.affected_answers.sum()),
                        rescued=int((~ref&ix).sum()),harmed=int((ref&~ix).sum()),
                        rescued_ids=';'.join(g.participant_id.to_numpy()[~ref&ix]),harmed_ids=';'.join(g.participant_id.to_numpy()[ref&~ix]),
                        correct_with_original_weights=int(g.fixed_original_weights_pred.eq(g.true).sum()),**stat(y,p)))
    gate=pd.DataFrame(gates);manual=gate[gate.manual_oral_grade.ne('未確認')].copy()
    write(out,'集約後の成績.csv',agg);write(out,'被験者別の判定.csv',result);write(out,'全回答_3モデルの確率.csv',answer_rows)
    write(out,'確認済み回答_特徴の寄与.csv',traces);write(out,'確認済み回答_候補ルールの反応.csv',manual)
    write(out,'全回答_候補ルールの反応.csv',gate);write(out,'内側の条件選択.csv',selection);write(out,'分割と採用条件.csv',folds)
    write(out,'今回の人による内容評価.csv',[dict(participant_id=p,question_id=q,manual_oral_grade=y) for (p,q),y in CASES.items()])
    (out/'validation.json').write_text(json.dumps(dict(baseline_probability_max_difference=maxerr,fit_count=e.fits,
        fixed_candidate_count=len(names)-1,hand_labels_not_used_for_fitting_or_rule_application=True,
        selection_objective='participant-level inner LOPO; accuracy, middle recall/precision not worse and accuracy or middle recall better; ties by total hits, middle hits, macro-F1, fixed candidate order',
        gates_use='post-merge VAD activity seconds, raw internal speech ratio, text and fused argmax; no true/predicted-correct flag, no person or question IDs',
        previous_28_are_not_independent_confirmatory_data=True,existing_inputs_unchanged=True),ensure_ascii=False,indent=2))
    print(f'{len(e.feature_cache)} training subsets; {e.fits} fits; reproduced prior per-answer probabilities, max error {maxerr:.3g}',flush=True)


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE/'common_audio_rule');o=ap.parse_args().out.resolve()
    if o==HERE or not o.is_relative_to(HERE):ap.error('Output must be under diagnosis/')
    run(o)
