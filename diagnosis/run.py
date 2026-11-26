"""Rerun the frozen comprehension model and one-factor diagnostic controls."""
import argparse, json, os, sys, warnings
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
os.environ.update(GRANULARITY_OUTPUT_DIR=str(HERE), MPLCONFIGDIR=str(HERE/'.matplotlib'),
                  JOBLIB_TEMP_FOLDER=str(HERE), NUMBA_CACHE_DIR=str(HERE/'.numba'),
                  PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
sys.path.insert(0,str(ROOT/'20261112/hierarchical_class_granularity'))
import experiment as ex
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import cohen_kappa_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from scipy.stats import fisher_exact
from scipy.stats.contingency import association
from audio_scan import scan, sha

SEED=20261126
LABELS=[0,1,2]
SOURCE=ROOT/'20261028/extended_vad_search'
HISTORY=ROOT/'20261123/audio_subset_holdout'
AUDIT=ROOT/'20261109/two_hour_research_audit'
AI=ROOT/'20261109/answer_label_independent_trial/outputs/run_ucqyxsb4'

def write(out,name,rows):
    pd.DataFrame(rows).to_csv(out/name,index=False,encoding='utf-8-sig')

def measure(y,p):
    cm=confusion_matrix(y,p,labels=LABELS)
    prec,rec,fs,supp=precision_recall_fscore_support(y,p,labels=LABELS,zero_division=0)
    return dict(n=len(y),correct=int(np.trace(cm)),accuracy=float(np.trace(cm)/len(y)),
                uar=float(rec[supp>0].mean()),macro_f1=float(fs.mean()),
                middle_recall=float(rec[1]) if supp[1] else np.nan,cm=cm.tolist())

def pool(p):
    v=np.sort(p,axis=1)
    w=np.maximum(v[:,-1]-v[:,-2],.05);w=w/w.sum()
    return w@p,w

class Data(ex.Data):
    def __init__(self):
        super().__init__()
        self.feature_adapter=ex.a.r
        self.x=self.g['d'].reset_index(drop=True)
        self.map=pd.read_csv(SOURCE/'recording_map.csv')
        assert self.map[['participant_id','question_id']].equals(self.x[['participant_id','question_id']])
        assert self.map.answer.nunique()==168 and self.map.baseline.nunique()==28
        self.slots=np.array([int(q[1:])-1 for q in self.x.question_id])
        self.reference=self.v[self.map.baseline.to_numpy()]
        self.raw=self.v[self.map.answer.to_numpy()]
        self.fit_cache={}
        self.extras={}
        self.unconverged=0

    def features(self,family,train_rows,normalize='relative',leak=False,question_center=True):
        ix=np.arange(len(self.x)) if leak else np.sort(train_rows)
        key=(family,tuple(ix),normalize,question_center)
        if key in self.fit_cache:return self.fit_cache[key]
        if family=='text':z=self.g['text']
        elif family in ('audio','fusion','fusion2'):
            z=self.raw.copy()
            if normalize=='relative':
                floor=np.maximum(np.median(abs(self.reference[ix]),axis=0)*.1,.001)
                z=(z-self.reference)/(abs(self.reference)+floor)
            if question_center:
                for q in range(6):
                    eligible=ix[self.slots[ix]==q]
                    if len(eligible):z[self.slots==q]-=np.median(z[eligible],axis=0)
            if family=='fusion2':z=z[:,:2]
            if family.startswith('fusion'):z=np.c_[self.g['text'],z]
        else:z=self.extras[family]
        pipeline=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),RobustScaler())
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning); z=pipeline.fit(z[ix]).transform(z)
        # Bounded cache: question and participant folds do not reuse every size subset.
        if len(self.fit_cache)>1200:self.fit_cache.clear()
        self.fit_cache[key]=z
        return z

    def predict(self,family,tr,te,c=.1,normalize='relative',leak=False,model='LR',question_center=True):
        y=self.coarse[self.who[tr]];x=self.features(family,tr,normalize,leak,question_center)
        present,counts=np.unique(y,return_counts=True)
        p=np.zeros((len(te),3));pt=np.zeros((len(tr),3))
        if family=='majority' or len(present)==1:
            p[:,present[counts.argmax()]]=1;pt[:,present[counts.argmax()]]=1
            return p,pt,0
        estimator=ex.classifier(c,None) if model=='LR' else SVC(C=c,kernel='rbf',probability=True,random_state=SEED)
        cw=len(tr)/(len(counts)*np.bincount(y,minlength=3)[y]);assert np.isclose(cw.sum(),len(tr))
        with warnings.catch_warnings(record=True) as zz:
            warnings.simplefilter('always',ConvergenceWarning)
            estimator.fit(x[tr],y,sample_weight=cw)
        self.unconverged += sum(issubclass(t.category,ConvergenceWarning) for t in zz)
        p[:,estimator.classes_]=estimator.predict_proba(x[te]);pt[:,estimator.classes_]=estimator.predict_proba(x[tr]);
        return p,pt,int(np.max(estimator.n_iter_))

def patient_aggregate(d,rows,p):
    ids=np.unique(d.who[rows]);pp=[];weights=np.zeros(len(rows))
    for i in ids:
        use=d.who[rows]==i;value,w=pool(p[use]);pp.append(value);weights[use]=w
    return ids,np.array(pp),weights

def evaluate(d,splits,scope,family,name=None,out_rows=None,out_answers=None,**kwargs):
    name=name or family
    folds=[];preds=[]
    for f,(train,test) in enumerate(splits,1):
        tr,te=d.rows(train),d.rows(test)
        assert not set(train)&set(test)
        if family=='majority':
            y=d.coarse[list(train)];pred=int(np.bincount(y,minlength=3).argmax()); p=np.eye(3)[np.full(len(te),pred)]
            trp=np.eye(3)[np.full(len(tr),pred)];nit=0
        else:p,trp,nit=d.predict(family,tr,te,**kwargs)
        ids,pp,w=patient_aggregate(d,te,p);train_ids,tp,_=patient_aggregate(d,tr,trp)
        fold=measure(d.coarse[ids],pp.argmax(1))
        folds.append(dict(scope=scope,model=name,fold=f,train_n=len(train),test_n=len(test),iterations=nit,
                          train_accuracy=float(np.mean(tp.argmax(1)==d.coarse[train_ids])),**fold))
        preds.extend(dict(scope=scope,model=name,fold=f,participant_id=d.ids[i],cohort=d.cohort[i],score=d.scores[i],
                          true=d.coarse[i],pred=int(v.argmax()),p_low=v[0],p_mid=v[1],p_high=v[2],confidence=v.max()) for i,v in zip(ids,pp))
        if out_answers is not None:
            out_answers.extend(dict(scope=scope,model=name,fold=f,participant_id=d.ids[d.who[j]],question_id=d.x.question_id[j],row=j,
                                    inherited_subject_label=d.coarse[d.who[j]],pred=int(v.argmax()),p_low=v[0],p_mid=v[1],p_high=v[2],confidence=v.max(),weight=vv)
                               for j,v,vv in zip(te,p,w))
    rows=pd.DataFrame(preds)
    summary=dict(scope=scope,model=name,unique_participants=int(rows.participant_id.nunique()),folds=len(folds),
                 fold_accuracy_sd=float(np.std([f['accuracy'] for f in folds],ddof=1)) if len(folds)>1 else np.nan,
                 mean_train_accuracy=float(np.mean([f['train_accuracy'] for f in folds])),**measure(rows.true,rows.pred))
    if out_rows is not None:out_rows.extend(preds)
    return summary,folds,rows

def stratified_splits(d):
    return [(tuple(a),tuple(b)) for a,b in StratifiedKFold(n_splits=4,shuffle=True,random_state=SEED).split(d.ids,d.coarse)]

def split_audit(d,lopo,g4,holdout,transfer,out):
    rows=[]
    src=pd.read_csv(ROOT/'20261022/onset_fluency_validation/private/source_manifest.csv')
    # session_id 'perovskite' / 'session1' is a protocol label, not a unique physical session.
    assert len(src)==168
    for scope,splits in [('lopo',lopo),('group4',g4),('holdout22_6',holdout),('old20_new8',transfer)]:
        for f,(tr,te) in enumerate(splits,1):
            a,b=d.rows(tr),d.rows(te)
            files1=set(d.map.answer[a])|set(d.map.baseline[a]);files2=set(d.map.answer[b])|set(d.map.baseline[b]);
            rows.append(dict(scope=scope,fold=f,train_ids=';'.join(d.ids[i] for i in tr),test_ids=';'.join(d.ids[i] for i in te),
                             shared_speakers=len(set(tr)&set(te)),shared_recording_ids=len(files1&files2),
                             shared_person_session_proxies=len(set(tr)&set(te)),
                             shared_question_ids=len(set(d.slots[a])&set(d.slots[b]))))
    write(out,'fold_split_audit.csv',rows)
    metadata=dict(classes=np.bincount(d.coarse).tolist(),old_class_counts=np.bincount(d.coarse[d.old],minlength=3).tolist(),
                  new_class_counts=np.bincount(d.coarse[d.new],minlength=3).tolist(),source_session_keys=src.session_id.value_counts().to_dict(),
                  snapshot_missing_text=int(d.x[['sentence_score','vocabulary_score']].isna().sum().sum()))
    return metadata

def eval_leakage_controls(d,lopo,out):
    records=[]
    for family in ('text','audio','fusion'):
        for scope in ('by_speaker','by_question_shared_speakers'):
            rows,probs=[],[]
            if scope=='by_speaker':splits=[(d.rows(tr),d.rows(te)) for tr,te in lopo]
            else:splits=[(np.flatnonzero(d.slots!=q),np.flatnonzero(d.slots==q)) for q in range(6)]
            # Both conditions omit question centering because an entirely held-out q has no training median.
            for tr,te in splits:
                p,_,_=d.predict(family,tr,te,question_center=False);rows.extend(te);probs.extend(p)
            rows=np.array(rows);p=np.array(probs);ids,pp,_=patient_aggregate(d,rows,p)
            records.append(dict(scope=scope,model=family,level='pooled_participant',**measure(d.coarse[ids],pp.argmax(1))))
            records.append(dict(scope=scope,model=family,level='answer_with_inherited_label',**measure(d.coarse[d.who[rows]],p.argmax(1))))
    write(out,'intentional_overlap_control.csv',records)
    # Perturb heldout features and reproduce the training transform, without touching disk.
    tr,te=lopo[0];tr=d.rows(tr);te=d.rows(te); audit=[]
    for leak in (False,True):
        start=d.features('fusion',tr,leak=leak).copy();d.fit_cache.clear()
        base=d.raw.copy();ref=d.reference.copy();txt=d.g['text'].copy()
        d.raw[te]+=100;d.reference[te]*=10;d.g['text'][te]+=100
        disturbed=d.features('fusion',tr,leak=leak)
        audit.append(dict(prep='all_rows_intentionally_wrong' if leak else 'train_only',train_matrix_max_change=float(abs(start[tr]-disturbed[tr]).max())))
        d.raw[:]=base;d.reference[:]=ref;d.g['text'][:]=txt;d.fit_cache.clear()
    write(out,'preprocessing_perturbation.csv',audit)

def source_reproduction(d,pred,out):
    z=np.load(HISTORY/'train27_test1_predictions.npz');i=list(z['schemes']).index('original')
    reference={}
    for f,a in enumerate(z['test_people'][:,0]):
        for name,token in [('text','text'),('audio','audio_012'),('fusion','fusion_012'),('fusion2','fusion_01')]:
            j=list(z['models']).index(token)
            reference[d.ids[int(a)],name]=z['probabilities'][f,i,j,0]
    rp=[]
    for name in ['text','audio','fusion','fusion2']:
        rows=pred[(pred.scope=='lopo')&(pred.model==name)]
        diff=[abs(row[['p_low','p_mid','p_high']].to_numpy(float)-reference[row.participant_id,name]).max() for _,row in rows.iterrows()]
        match=[int(row.pred)==reference[row.participant_id,name].argmax() for _,row in rows.iterrows()]
        rp.append(dict(model=name,prob_max_abs_difference=max(diff),match_predictions=sum(match),n=len(match)))
        assert all(match) and max(diff)<1e-6,(name,max(diff))
    write(out,'reproduction.csv',rp)

def label_audit(d,out):
    q=pd.read_csv(AI/'新規_回答内容ラベル168.csv')
    human=pd.read_csv(AUDIT/'review_packet/人間確認_記入欄.csv')
    score=pd.read_csv(ROOT/'20261112/item_difficulty_weighting/再採点_全28名.csv').set_index('participant_id').loc[d.ids]
    v=np.searchsorted([36,56],score['再採点点数'],side='right')
    rows=[]
    def pair(name,a,b):
        rows.append(dict(comparison=name,n=len(a),agreement=float(np.mean(np.asarray(a)==np.asarray(b))),
                         kappa=float(cohen_kappa_score(a,b,labels=LABELS)),cm=confusion_matrix(a,b,labels=LABELS).tolist()))
    pair('original_vs_all28_difficulty_weights',d.coarse,v)
    q=q.merge(d.x[['participant_id','question_id']],on=['participant_id','question_id'],validate='one_to_one')
    q['coded']=q.answer_label.map(dict(zip(ex.LABELS,LABELS)))
    q['person']=q.participant_id.map(dict(zip(d.ids,d.coarse)))
    assert len(q)==168 and q.coded.notna().all()
    pair('written_person_vs_AI_oral_answer',q.person,q.coded)
    agree=pd.read_csv(AUDIT/'labels/agreement_with_prior_ai.csv')
    agree.to_csv(out/'ai_version_agreement_archived.csv',index=False)
    write(out,'label_comparisons.csv',rows)
    paper=score[[f'問{i}_正誤' for i in range(1,26)]].to_numpy(float)
    reliability=[]
    for name,ix in [('all',np.arange(28)),('old20',d.old),('new8',d.new)]:
        x=paper[ix];kr=25/24*(1-x.var(axis=0,ddof=1).sum()/x.sum(1).var(ddof=1))
        reliability.append(dict(cohort=name,n=len(ix),KR20=kr,score_min=d.scores[ix].min(),score_max=d.scores[ix].max()))
    write(out,'paper_reliability.csv',reliability)
    return q[['participant_id','question_id','answer_label','review_required']].rename(columns={'answer_label':'provisional_AI_answer_label'}),dict(
        sheet_human_nonmissing=int(human.human_label.notna().sum()),sheet_human_sample_rows=len(human),
        provisional_nonuniform_people=int((q.groupby('participant_id').coded.nunique()>1).sum()),
        labels_changed_weighting=int(sum(v!=d.coarse)),weighted_class_counts=np.bincount(v,minlength=3).tolist())

def identity_and_curves(d,g4,out):
    ident=[]
    for feature,x in [('current_raw_audio3',d.raw),('mfcc',d.extras['mfcc']),('quiet_mfcc',d.extras['quiet_mfcc'])]:
        count=[]
        for q in range(6):
            t=d.slots==q
            pipe=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),SVC(C=1,random_state=SEED))
            pipe.fit(x[~t],d.who[~t]);sd=pipe.predict(x[t]);count.extend(sd==d.who[t])
            ident.append(dict(feature=feature,heldout_question=f'q{q+1}',n=int(t.sum()),accuracy=float(np.mean(sd==d.who[t])),chance=1/28))
        ident.append(dict(feature=feature,heldout_question='all',n=len(count),accuracy=float(np.mean(count)),chance=1/28))
    write(out,'speaker_identity_probe.csv',ident)
    # Leakage probe above is intentional; here all test participants remain entirely held out.
    lc=[];cv=[];rng=np.random.default_rng(SEED)
    for f,(train,test) in enumerate(g4,1):
        te=d.rows(test)
        def emit(table,tag,people,tr,c,family):
            p,pt,nit=d.predict(family,tr,te,c=c)
            tei,tep,_=patient_aggregate(d,te,p);tri,trp,_=patient_aggregate(d,tr,pt)
            table.append(dict(fold=f,model=family,C=c,n_train_people=len(people),repeat=tag,iterations=nit,
                              train_accuracy=float(np.mean(trp.argmax(1)==d.coarse[tri])),
                              valid_accuracy=float(np.mean(tep.argmax(1)==d.coarse[tei]))))
        for c in (.001,.01,.1,1,10,100):
            emit(cv,1,train,d.rows(train),c,'fusion')
        for rep in range(8):
            # Nested subsets across sizes with each class represented in the smallest subset.
            parts=[list(rng.permutation([i for i in train if d.coarse[i]==c])) for c in LABELS]
            order=[a.pop() for a in parts];order.extend(rng.permutation(sum(parts,[])))
            for n in (6,9,12,16,21):
                people=order[:n];tr=d.rows(people)
                for family in ('fusion','mfcc'):emit(lc,rep+1,people,tr,.1,family)
    write(out,'learning_curve_folds.csv',lc);write(out,'validation_curve_folds.csv',cv)
    smoke=[]
    tr_people=[int(np.flatnonzero(d.coarse==c)[0]) for c in LABELS];tr=d.rows(tr_people)
    tiny=np.array([d.person_rows[i][0] for i in tr_people]);x=d.features('fusion',tr)
    for kernel in (False,True):
        est=ex.classifier(10000,None) if not kernel else SVC(C=10000,gamma='scale',random_state=SEED)
        est.fit(x[tiny],d.coarse[d.who[tiny]]);smoke.append(dict(model='RBF' if kernel else 'LR',n_train=len(tiny),acc=est.score(x[tiny],d.coarse[d.who[tiny]])))
    write(out,'tiny_fit_smoke.csv',smoke)

def diagnostics(d,inv,pp,ap,q,out):
    pa=pp[(pp.scope=='lopo')&(pp.model=='fusion')].copy().sort_values('participant_id');pa['error']=pa.true!=pa.pred
    aa=ap[(ap.scope=='lopo')&(ap.model=='fusion')].copy()
    aud=inv[inv.kind=='answer'].merge(aa,on=['participant_id','question_id'],validate='one_to_one');
    aud=aud.merge(q,on=['participant_id','question_id'],how='left',validate='one_to_one')
    tmap={p:r for p,r in zip(pa.participant_id,pa.error)}
    aud['subject_error']=aud.participant_id.map(tmap);aud['answer_disagrees_with_person_label']=aud.inherited_subject_label!=aud.pred
    aud['annotated_oral_class']=aud.provisional_AI_answer_label.map(dict(zip(ex.LABELS,LABELS)))
    aud['appears_wrong_vs_AI_not_gold']=aud.annotated_oral_class!=aud.pred
    aud['raw_first_activity_s'] = d.raw[aud.row,0]
    aud['raw_continuous_speech_s'] = d.raw[aud.row,1]
    aud['raw_internal_speech_ratio'] = d.raw[aud.row,2]
    cases=[]
    for scope in ['lopo','old20_new8']:
        persons=pp[(pp.scope==scope)&(pp.model=='fusion')];persons=persons[persons.true!=persons.pred];
        local=aud.drop(columns=[c for c in aa.columns if c not in ('participant_id','question_id','row')],errors='ignore')
        local=local.merge(ap[(ap.scope==scope)&(ap.model=='fusion')].drop(columns=['row']),on=['participant_id','question_id'])
        for r in persons.itertuples():
            found=local[local.participant_id==r.participant_id].copy()
            prob=found[['p_low','p_mid','p_high']].to_numpy()
            found['wrong_vs_true_weighted_margin']=found.weight*(prob[:,r.pred]-prob[:,r.true])
            found['subject_true']=ex.LABELS[r.true];found['subject_pred']=ex.LABELS[r.pred];found['subject_confidence']=r.confidence
            found['answer_prediction']=found.pred.map(dict(zip(LABELS,ex.LABELS)))
            cases.append(found.nlargest(3,'wrong_vs_true_weighted_margin'))
    for r in pa[(~pa.error)&pa.true.eq(1)].head(2).itertuples():
        found=aud[aud.participant_id==r.participant_id].nlargest(2,'weight').copy()
        found['subject_true']='中';found['subject_pred']='中';found['subject_confidence']=r.confidence
        found['answer_prediction']=found.pred.map(dict(zip(LABELS,ex.LABELS)));found['scope']='lopo_mid_correct_control';cases.append(found)
    review=pd.concat(cases,ignore_index=True).drop_duplicates(['participant_id','question_id'])
    cols=['scope','participant_id','question_id','file','subject_true','subject_pred','subject_confidence','answer_prediction','confidence','weight',
          'wrong_vs_true_weighted_margin','duration_s','level_contrast_db','non_activity_fraction','raw_first_activity_s','raw_continuous_speech_s',
          'raw_internal_speech_ratio','provisional_AI_answer_label','review_required']
    review[cols].head(50).to_csv(out/'listening_candidates_private.csv',index=False,encoding='utf-8-sig')
    review[['file']].assign(review_code=[f'L{i+1:02d}' for i in range(len(review))],speech_start_s='',content_start_s='',
                            breath_noise_filler='',content_grade='',note='').to_csv(out/'listening_blind_private.csv',index=False,encoding='utf-8-sig')
    write(out,'answer_error_diagnostics_private.csv',aud.drop(columns=['sha256','pcm16k_sha256']))
    # Error composition by exclusive true->pred pattern; upper bound assumes perfect repair with no newly introduced errors.
    errors=[]
    for scope in ['lopo','old20_new8']:
        p=pp[(pp.scope==scope)&(pp.model=='fusion')];wrong=p[p.true!=p.pred];
        for (t,g),v in wrong.groupby(['true','pred']):errors.append(dict(scope=scope,true=ex.LABELS[t],pred=ex.LABELS[g],n=len(v),
            share_of_errors=len(v)/len(wrong),one_pattern_max_gain=len(v)/len(p),max_accuracy_if_only_this_pattern_fixed=(len(p)-len(wrong)+len(v))/len(p)))
    write(out,'error_composition.csv',errors)
    # Participant rows: use per-person mean exposure, to avoid treating their six recordings as six independent observations.
    cov=['duration_s','rms_dbfs','non_activity_fraction','level_contrast_db']
    per=pa.merge(aud.groupby('participant_id')[cov].mean().reset_index(),on='participant_id',validate='one_to_one')
    cross=[]
    for key in ('cohort','true','duration_s','rms_dbfs','non_activity_fraction','level_contrast_db'):
        bins=pd.qcut(per[key],3,duplicates='drop').astype(str) if key in cov else per[key]
        for value,block in per.groupby(bins):cross.append(dict(unit='participant',variable=key,bin=str(value),n=len(block),errors=int(block.error.sum()),rate=block.error.mean()))
    for key in ('question_id','sample_rate','channels','cohort',*cov):
        bins=pd.qcut(aud[key],3,duplicates='drop').astype(str) if key in cov else aud[key]
        for value,block in aud.groupby(bins):cross.append(dict(unit='answer_vs_inherited_label_descriptive',variable=key,bin=str(value),n=len(block),
            errors=int(block.answer_disagrees_with_person_label.sum()),rate=block.answer_disagrees_with_person_label.mean()))
    write(out,'errors_by_condition.csv',cross);write(out,'participant_diagnostics.csv',per)
    pa=pd.crosstab(per.cohort,per.true);p2=pd.crosstab(aud.cohort,aud.sample_rate);p3=pd.crosstab(aud.cohort,aud.channels)
    conf=[]
    for concept,c in [('cohort_vs_original_class_people',pa),('cohort_vs_rates_answers',p2),('cohort_vs_channels_answers',p3),
                      ('question_vs_class_inherited',pd.crosstab(aud.question_id,aud.inherited_subject_label)),
                      ('question_vs_class_AI',pd.crosstab(aud.question_id,aud.annotated_oral_class))]:
        for i in c.index:
            for j in c.columns:conf.append(dict(cross=concept,row=i,column=j,count=c.at[i,j],
                cramers_v=association(c.to_numpy()) if min(c.shape)>1 else np.nan))
    write(out,'confound_tables.csv',conf)
    rates=aud.groupby(['cohort','sample_rate','channels','kind']).size().reset_index(name='n');write(out,'recording_format_by_cohort.csv',rates)
    m=(per.cohort=='new8');table=pd.crosstab(m,per.error);odds,pval=fisher_exact(table)
    return dict(review_count=min(len(review),50), cohort_error_fisher_p=float(pval),cohort_error_odds=float(odds))

def uncertainties(pp,folds,out):
    rng=np.random.default_rng(SEED);rows=[]
    for scope in ('lopo','old20_new8','group4','holdout22_6'):
        sub=pp[pp.scope==scope];ref=sub[sub.model=='text'].set_index(['fold','participant_id'])
        for model in ('fusion','audio','mfcc','quiet_mfcc','fusion_no_person_norm'):
            b=sub[sub.model==model].set_index(['fold','participant_id']);
            if b.empty:continue
            assert set(ref.index)==set(b.index);b=b.loc[ref.index];assert np.array_equal(ref.true,b.true)
            ca=(ref.true==ref.pred);cb=(b.true==b.pred);delta=cb.astype(int)-ca.astype(int)
            d=delta.to_numpy(); byperson=delta.groupby('participant_id').mean().to_numpy()
            btr=byperson[rng.integers(0,len(byperson),size=(10000,len(byperson)))].mean(axis=1)
            byfold=delta.groupby('fold').mean()
            rows.append(dict(scope=scope,compared_to='text',model=model,n_events=len(d),n_speakers=len(byperson),rescued=int((d==1).sum()),
                             worsened=int((d==-1).sum()),delta_accuracy=float(d.mean()),paired_per_person_boot_p025=float(np.quantile(btr,.025)),
                             paired_per_person_boot_p975=float(np.quantile(btr,.975)),sd_paired_fold_delta=byfold.std(ddof=1),
                             fold_split_p025=byfold.quantile(.025),fold_split_p975=byfold.quantile(.975)))
    write(out,'paired_uncertainty.csv',rows)

def run(outdir):
    tables=outdir/'tables';fig=outdir/'figures'
    for p in (tables,fig):p.mkdir(parents=True,exist_ok=True)
    d=Data();print('frozen inputs loaded',flush=True)
    lopo=d.splits('all28');transfer=d.splits('old20_to_new8');g4=stratified_splits(d)
    st=pd.read_csv(HISTORY/'splits.csv');st=st[st.scope=='train22_test6'].head(100)
    lookup={p:i for i,p in enumerate(d.ids)}
    holdout=[tuple(tuple(lookup[p] for p in z.split(';')) for z in (r.train_ids,r.test_ids)) for r in st.itertuples()]
    metadata=split_audit(d,lopo,g4,holdout,transfer,tables)
    inv,mfcc,quiet,raw_quality=scan(ROOT,d,tables);print('audio inventory, MFCC and duplicates complete',flush=True)
    i=d.map.answer.to_numpy();d.extras.update(mfcc=mfcc[i],quiet_mfcc=quiet[i],
        format_only=inv.loc[i,['sample_rate','channels']].to_numpy())
    assert len(d.raw)==168 and len(d.reference)==168
    summary=[];folds=[];pp=[];ap=[]
    def add(splits,sc,fam,name=None,save_answers=False,**kw):
        z,q,_=evaluate(d,splits,sc,fam,name,pp,ap if save_answers else None,**kw);summary.append(z);folds.extend(q)
    for scope,splits in [('lopo',lopo),('old20_new8',transfer),('group4',g4),('holdout22_6',holdout)]:
        for family in ('majority','text','audio','fusion','mfcc','quiet_mfcc','format_only'):
            add(splits,scope,family,save_answers=scope in ('lopo','old20_new8') and family in ('fusion','text','audio'))
        add(splits,scope,'fusion','fusion_no_person_norm',normalize='none')
        if scope in ('lopo','old20_new8'):
            add(splits,scope,'fusion2');add(splits,scope,'mfcc','mfcc_rbf',model='RBF',c=.1)
            add(splits,scope,'fusion','fusion_leaky_all_preprocess',leak=True)
    preds=pd.DataFrame(pp);answers=pd.DataFrame(ap)
    source_reproduction(d,preds,tables);eval_leakage_controls(d,lopo,tables)
    print('model reproduction and one-factor controls complete',flush=True)
    write(tables,'metrics.csv',summary);write(tables,'fold_metrics.csv',folds)
    write(tables,'participant_predictions.csv',preds);write(tables,'answer_predictions.csv',answers)
    class_rows=[]
    for (sc,fam),block in preds.groupby(['scope','model']):
        cm=confusion_matrix(block.true,block.pred,labels=LABELS)
        px,rx,fx,nx=precision_recall_fscore_support(block.true,block.pred,labels=LABELS,zero_division=0)
        for i in LABELS:class_rows.append(dict(scope=sc,model=fam,cls=ex.LABELS[i],support=int(nx[i]),precision=px[i] if cm[:,i].sum() else np.nan,
                                             recall=rx[i] if nx[i] else np.nan,f1=fx[i] if nx[i] else np.nan))
    write(tables,'class_metrics.csv',class_rows)
    q,labels=label_audit(d,tables); err=diagnostics(d,inv,preds,answers,q,tables)
    uncertainties(preds,folds,tables);identity_and_curves(d,g4,tables)
    inv_after=[sha(ROOT/f) for f in inv.file]
    raw_quality['input_raw_unchanged_during_run']=bool(np.array_equal(inv_after,inv.sha256))
    raw_quality['unconverged_LR']=d.unconverged
    assert raw_quality['input_raw_unchanged_during_run']
    result=dict(seed=SEED,metadata=metadata,raw_quality=raw_quality,labels=labels,errors=err,
                versions=dict(numpy=np.__version__,pandas=pd.__version__,sklearn=__import__('sklearn').__version__,librosa=__import__('librosa').__version__))
    (tables/'run_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    from plots import plots
    plots(tables,fig)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE);a=p.parse_args();pout=a.out.resolve()
    if not pout.is_relative_to(HERE):p.error('Output must stay under diagnosis/')
    run(pout)
