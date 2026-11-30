"""Nested, participant-separated exploration of alternative score definitions/features/classifiers."""
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

from run import Data, HERE, ROOT, np, pd, ex, sha, write, argparse
from compare_paper_scoring_lopo import item_weights, irt_fit, irt_score, METHODS, EDGES
from scipy.special import expit, softmax
from scipy.stats import rankdata
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

DIR=HERE/'scoring_feature_classifier_search_verified'
AUDIO=ROOT/'20261113/weighted_score_audio_correlations'
SEM=ROOT/'20261112/estimation_method_study/semantic/answer_features.csv'
SCORES=ROOT/'20261112/item_difficulty_weighting/正誤行列_匿名.csv'
INPUTS=[AUDIO/'answer_features_168.csv',AUDIO/'baseline_features_28.csv',AUDIO/'feature_dictionary.csv',SEM,SCORES]
MODS=('text','audio','fusion')
RECIPES=('legacy','add1','add3','rank3','novel3','stable_add2','stable_rank3')
OPTIONS=(
    ('LR',.1),('LR',.5),
    ('SVM-linear',.1),('SVM-linear',1.),
    ('SVM-RBF',(.5,.3)),('SVM-RBF',(3.,1.)),
    ('LDA',.3),('LDA',.8),
    ('kNN',5),('kNN',11),
    ('ExtraTrees',3),('ExtraTrees',8),
    ('Ordinal-LR',.1),('Ordinal-LR',.5),
    ('Score-Ridge',10.),('Score-Ridge',60.),
)
GROUPS=tuple(dict.fromkeys(k for k,_ in OPTIONS))
CLASS_LABELS=['低','中','高']
SEED=2026113001
STUDY=None


def rankcorr(a,b,minn=6):
    good=np.isfinite(a)&np.isfinite(b)
    if sum(good)<minn: return np.nan
    a,b=rankdata(a[good]),rankdata(b[good])
    a-=a.mean();b-=b.mean()
    ab=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/ab) if ab else np.nan


def norm_rank_matrix(a,b,minn):
    # Most columns are complete. Handle missing columns individually below.
    n=len(a);ans=np.full(a.shape[1],np.nan)
    if n<minn: return ans
    good=np.isfinite(a).all(0)
    y=rankdata(b);y-=y.mean()
    if good.any():
        z=rankdata(a[:,good],axis=0);z-=z.mean(0)
        den=np.linalg.norm(z,axis=0)*np.linalg.norm(y)
        ans[good]=np.divide(y@z,den,out=np.full(sum(good),np.nan),where=den>0)
    for j in np.flatnonzero(~good):
        ans[j]=rankcorr(a[:,j],b,minn)
    return ans


def pairmat(x):
    with np.errstate(invalid='ignore',divide='ignore'):
        a=rankdata(x,axis=0);a-=a.mean(0)
        den=np.linalg.norm(a,axis=0);den=den[:,None]*den[None,:]
        return np.divide(a.T@a,den,out=np.zeros_like(den),where=den>0)


class Study:
    def __init__(self,algorithms,methods):
        self.d=d=Data()
        self.methods=methods
        self.options=algorithms
        self.fold_sources={}
        self.x=pd.read_csv(SCORES).set_index('participant_id').loc[d.ids].to_numpy(float)
        assert np.array_equal(4*self.x.sum(1),d.scores)
        assert len(d.ids)==28 and len(d.person_rows)==28
        pairs=pd.MultiIndex.from_frame(d.x[['participant_id','question_id']])
        def read(p):
            a=pd.read_csv(p).set_index(['participant_id','question_id'],verify_integrity=True)
            assert len(a)==len(pairs) and set(a.index)==set(pairs)
            return a.loc[pairs]
        aud=read(INPUTS[0]);base=pd.read_csv(INPUTS[1]).set_index('participant_id',verify_integrity=True)
        fd=pd.read_csv(INPUTS[2])
        pure=fd[fd.baseline_available.eq(True)].feature.tolist()
        self.aud=aud[pure].to_numpy(float)
        self.bas=base.loc[d.x.participant_id,pure].to_numpy(float)
        assert len(pure)==26 and np.allclose(self.aud[:,[pure.index(k) for k in ['onset','run_mean','ratio']]],d.raw)
        sf=read(SEM)
        sn=['reference_similarity','question_similarity','concept_coverage','misconception_count','no_answer','log_characters']
        self.sem=sf[sn].to_numpy(float)
        self.db=np.array([k.startswith('active_db_') for k in pure])
        tbase=['文章難易度','専門語彙難易度'];abase=['発声待ち時間（従来補正）','平均連続発話時間（従来補正）','内部発話割合（従来補正）']
        snj=['参考回答との類似度','設問との類似度','重要概念の被覆率','誤概念パターン数','無回答表現','文字数（対数）']
        aj=fd[fd.baseline_available.eq(True)].set_index('feature').loc[pure].name_ja.tolist()
        self.names=tbase+abase+snj+[f'{n}（補正前）' for n in aj]+[f'{n}（基準補正）' for n in aj]
        self.sources=['tx0','tx1','onset','run_mean','ratio']+sn+pure+pure
        self.cols={'text':[0,1],'audio':[2,3,4],'fusion':list(range(5))}
        self.ext={'text':list(range(5,11)),'audio':list(range(11,len(self.names))),
                  'fusion':list(range(5,len(self.names)))}
        self.text_indices=set(self.cols['text']+self.ext['text'])
        self.nh=self.d.person_rows

    def calibrate(self,tr):
        w,_,_=item_weights(self.x[tr])
        w={k:self.x@v for k,v in w.items() if k in self.methods}
        if 'irt' in self.methods:
            a,b,_=irt_fit(self.x[tr]);w['irt'],_=irt_score(self.x,a,b)
        return w

    def prepared(self,train):
        d=self.d
        key=tuple(train)
        if key in self.fold_sources:
            return self.fold_sources[key]
        tr=d.rows(train)
        mat=d.matrix(tuple(train),'fusion')
        d.matrices.clear()
        floors=np.fmax(np.nanmedian(abs(self.bas[tr]),axis=0)*.1,.001)
        rel=(self.aud-self.bas)/(abs(self.bas)+floors)
        rel[:,self.db]=self.aud[:,self.db]-self.bas[:,self.db]
        all_new=np.c_[self.sem,self.aud,rel]
        for q in range(6):
            used=tr[d.slots[tr]==q]
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                med=np.nanmedian(all_new[used],axis=0)
            all_new[d.slots==q]-=np.where(np.isfinite(med),med,0.)
        imp=SimpleImputer(strategy='median',keep_empty_features=True).fit(all_new[tr])
        new=imp.transform(all_new)
        new=RobustScaler().fit(new[tr]).transform(new)
        full=np.c_[mat,new]
        per=np.zeros((28,full.shape[1]))
        for pid in range(28):
            rows=self.nh[pid]
            raw=all_new[rows]
            n=np.isfinite(raw).sum(0)
            avg=np.divide(np.nansum(raw,axis=0),n,out=np.full(raw.shape[1],np.nan),where=n>=3)
            per[pid]=np.r_[mat[rows].mean(0),avg]
        v=np.array([full[self.nh[i]].mean(0) for i in train])
        pack=(full,per,pairmat(v),self.calibrate(train))
        self.fold_sources[key]=pack
        return pack

    def recipes(self,train,per,pair,score,mode):
        base=self.cols[mode];ext=self.ext[mode]
        subset=base+ext
        tr=np.asarray(train)
        rho=np.full(len(self.names),np.nan)
        rho[subset]=norm_rank_matrix(per[tr][:,subset],score[tr],max(16,int(np.ceil(.7*len(tr)))))
        refs=[tr[self.d.cohort[tr]==grp] for grp in ('old20','new8')]
        groups=[]
        for rr in refs:
            field=np.full(len(self.names),np.nan)
            field[subset]=norm_rank_matrix(per[rr][:,subset],score[rr],5)
            groups.append(field)
        stable=np.isfinite(rho)&(rho*groups[0]>0)&(rho*groups[1]>0)
        def pick(cand,k,start,screen):
            cols=list(start)
            rank=sorted(cand,key=lambda j:(-abs(rho[j]) if np.isfinite(rho[j]) else 1,j))
            rank=[j for j in rank if np.isfinite(rho[j]) and abs(rho[j])>=.30 and (not screen or stable[j])]
            # In a joint-input condition keep one feature of each modality.
            # If the score/cross-cohort criterion yields none, retain one legacy feature.
            if mode=='fusion' and not start:
                for want_text in (True,False):
                    candidates=[j for j in rank if (j in self.text_indices)==want_text]
                    default=[j for j in base if (j in self.text_indices)==want_text]
                    acceptable=[j for j in candidates if not any(abs(pair[i,j])>=.85 for i in cols)]
                    cols.append(acceptable[0] if acceptable else default[0])
            for j in rank:
                if len(cols)>=len(start)+k:break
                if any(self.sources[i]==self.sources[j] or abs(pair[i,j])>=.85 for i in cols):continue
                cols.append(j)
            return tuple(sorted(cols if cols else base))
        return {
            'legacy':tuple(base),'add1':pick(ext,1,base,False),'add3':pick(ext,3,base,False),
            'rank3':pick(subset,3,[],False),'novel3':pick(ext,3,[],False),
            'stable_add2':pick(ext,2,base,True),'stable_rank3':pick(subset,3,[],True)
        },rho,groups

    def run_fold(self,train,test,scope,outer=True):
        train=np.asarray(train,dtype=int);test=np.asarray(test,dtype=int)
        assert not np.intersect1d(train,test).size
        mat,per,pair,targets=self.prepared(train)
        tr=self.d.rows(train)
        te=np.concatenate([self.nh[i] for i in test])
        group=self.d.who[tr]
        pred={}; info={}
        for method,s in targets.items():
            labels=np.searchsorted(EDGES,np.round(s,10),side='right')
            y=labels[group];counts=np.bincount(y,minlength=3);present=np.flatnonzero(counts)
            sample=len(tr)/(len(present)*counts[y]);lookup={}
            if outer:
                info[method]=dict(scores=s[test],labels=labels[test],train_counts=counts//6)
            for mode in MODS:
                recipes,rho,gr=self.recipes(train,per,pair,s,mode)
                if outer:
                    info[method,mode]=(recipes,rho,gr)
                for recipe,columns in recipes.items():
                    assert mode!='fusion' or (set(columns)&self.text_indices and set(columns)-self.text_indices)
                    xx=mat[tr][:,columns];zz=mat[te][:,columns]
                    for k,(family,opt) in enumerate(self.options):
                        key=(columns,k)
                        if key not in lookup:
                            lookup[key]=classify(family,opt,xx,zz,y,s[group],sample,present,counts)
                        pred[method,mode,recipe,k]=lookup[key]
        return pred,info


def aggregate(raw):
    p=raw.reshape(-1,6,3)
    z=np.sort(p,axis=-1)
    w=np.maximum(z[:,:,-1]-z[:,:,-2],.05)
    return np.einsum('pq,pqk->pk',w/w.sum(1,keepdims=True),p)


def classify(fam,opt,x,z,y,sample_scores,weights,present,counts):
    if len(present)==1:
        p=np.zeros((len(z),3));p[:,present[0]]=1
        return aggregate(p),np.full(len(z)//6,np.nan)
    score=np.full(len(z)//6,np.nan)
    if fam=='Score-Ridge':
        reg=Ridge(alpha=opt).fit(x,sample_scores)
        a=reg.predict(z)
        # Classify the mean predicted continuous score using the same score thresholds.
        score=a.reshape(-1,6).mean(1);pred=np.searchsorted(EDGES,score,side='right')
        return np.eye(3)[pred],score
    if fam=='Ordinal-LR':
        ge=[]
        for b in (1,2):
            tar=y>=b
            if tar.all() or not tar.any():
                pr=np.repeat(float(tar[0]),len(z))
            else:
                clf=LogisticRegression(C=opt,max_iter=1500,solver='lbfgs').fit(x,tar,sample_weight=weights)
                pr=clf.predict_proba(z)[:,1]
            ge.append(pr)
        low,high=ge
        bad=high>low
        # Nearest monotone pair for two cumulative probabilities.
        mean=(low[bad]+high[bad])/2;low[bad]=mean;high[bad]=mean
        p=np.c_[1-low,low-high,high];p[:,counts==0]=0.
        den=p.sum(1,keepdims=True)
        return aggregate(np.divide(p,den,out=np.tile(np.isin(range(3),present)/len(present),(len(z),1)),where=den>0)),score
    if fam=='LR':
        m=ex.classifier(opt,None).fit(x,y,sample_weight=weights)
    elif fam.startswith('SVM'):
        m=SVC(C=opt if fam.endswith('linear') else opt[0],kernel='linear' if fam.endswith('linear') else 'rbf',
              gamma='scale' if fam.endswith('linear') else opt[1]/x.shape[1],
              decision_function_shape='ovr').fit(x,y,sample_weight=weights)
    elif fam=='LDA':
        m=LinearDiscriminantAnalysis(solver='lsqr',shrinkage=opt,priors=np.ones(len(present))/len(present)).fit(x,y)
    elif fam=='kNN':
        m=KNeighborsClassifier(n_neighbors=opt,weights='distance',algorithm='brute',n_jobs=1).fit(x,y)
    elif fam=='ExtraTrees':
        m=ExtraTreesClassifier(n_estimators=20,max_features=1.,min_samples_leaf=opt,max_depth=5,
                               random_state=SEED,n_jobs=1).fit(x,y,sample_weight=weights)
    else: raise KeyError(fam)
    if fam.startswith('SVM'):
        margins=m.decision_function(z)
        # Convert margins to a common non-calibrated score for the same pooling rule.
        q=softmax(margins,axis=1) if margins.ndim==2 else np.c_[1-expit(2*margins),expit(2*margins)]
    else:
        q=m.predict_proba(z)
        if fam=='kNN':
            q=q/counts[m.classes_]
            q=q/q.sum(1,keepdims=True)
    p=np.zeros((len(z),3));p[:,m.classes_]=q
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    return aggregate(p),score


def init(options,methods):
    global STUDY
    STUDY=Study(options,methods)


def values(y,z):
    cm=np.bincount(3*y+z,minlength=9).reshape(3,3)
    c=cm.diagonal();support=cm.sum(1);n=cm.sum()
    den=support+cm.sum(0)
    macro=np.divide(2*c,den,out=np.zeros(3),where=den>0).mean()
    r=np.divide(c,support,out=np.full(3,np.nan),where=support>0)
    return float(macro),float(np.nanmean(r)),int(c.sum()),cm,r


def outer(job):
    scope,train,test=job
    d=STUDY.d
    ip={}
    itruth={method:[] for method in STUDY.methods}
    STUDY.fold_sources.clear()
    for v in train:
        small=[i for i in train if i!=v]
        pp,ii=STUDY.run_fold(small,[v],scope)
        for key,(prob,_) in pp.items():
            ip.setdefault(key,[]).append(int(prob[0].argmax()))
        for method in STUDY.methods:
            itruth[method].append(int(ii[method]['labels'][0]))
    op,oi=STUDY.run_fold(train,test,scope)
    detail=[];diagnostics=[];selected=[]; choices=[]
    for method in STUDY.methods:
        yy=np.array(itruth[method])
        for mode in MODS:
            rr,rh,coh=oi[method,mode]
            grade={}
            ids=';'.join(d.ids[v] for v in test)
            for (mm,dd,recipe,k),pp in ip.items():
                if (mm,dd)!=(method,mode):continue
                f1,ba,acc,_,_=values(yy,np.array(pp))
                rank=(f1,ba,acc,-RECIPES.index(recipe),-k)
                grade[recipe,k]=rank
                fam,opt=STUDY.options[k]
                p,score=op[method,mode,recipe,k]
                for dest,q,raw,y,s in zip(test,p,score,oi[method]['labels'],oi[method]['scores']):
                    detail.append(dict(scope=scope,person=d.ids[dest],method=method,mode=mode,recipe=recipe,k=k,
                                       classifier=fam,param=str(opt),truth=int(y),pred=int(q.argmax()),true_score=s,
                                       predicted_score=raw,p_low=q[0],p_mid=q[1],p_high=q[2]))
                diagnostics.append(dict(scope=scope,outer_test=ids,method=method,mode=mode,recipe=recipe,k=k,
                                        classifier=fam,param=str(opt),inner_macro_f1=f1,inner_UAR=ba,inner_correct=acc,
                                        features=';'.join(STUDY.names[j] for j in rr[recipe]),
                                        abs_score_rho=';'.join(f'{abs(rh[j]):.4f}' for j in rr[recipe])))
            stages={
                '従来LR・従来特徴':lambda r,k:r=='legacy' and k==0,
                '特徴だけ選ぶ（LR固定）':lambda r,k:k==0,
                '分類器だけ選ぶ（従来特徴）':lambda r,k:r=='legacy',
                '特徴と分類器を同時選択':lambda r,k:True,
                '従来以外の特徴と分類器を選択':lambda r,k:r!='legacy',
            }
            stages.update({'分類器別：'+fam:lambda r,k,f=fam:STUDY.options[k][0]==f for fam in dict.fromkeys(g for g,_ in STUDY.options)})
            for stage,pred in stages.items():
                recipe,k=max((key for key in grade if pred(*key)),key=lambda key:grade[key])
                fam,opt=STUDY.options[k];p,ss=op[method,mode,recipe,k]
                cols=rr[recipe]
                for j,dest in enumerate(test):
                    y=int(oi[method]['labels'][j]);q=p[j]
                    selected.append(dict(scope=scope,person=d.ids[dest],method=method,mode=mode,stage=stage,recipe=recipe,
                                         classifier=fam,param=str(opt),truth=y,pred=int(q.argmax()),p_low=q[0],p_mid=q[1],p_high=q[2],
                                         true_score=oi[method]['scores'][j],predicted_score=ss[j]))
                choices.append(dict(scope=scope,outer_test=ids,method=method,mode=mode,stage=stage,recipe=recipe,
                                    classifier=fam,param=str(opt),inner_macro_f1=grade[recipe,k][0]))
            for recipe,cols in rr.items():
                for j in cols:
                    choices.append(dict(scope=scope,outer_test=ids,method=method,mode=mode,stage='特徴の選択',recipe=recipe,
                                        feature=STUDY.names[j],rho=rh[j],rho_old=coh[0][j],rho_new=coh[1][j]))
    return pd.DataFrame(detail),pd.DataFrame(diagnostics),pd.DataFrame(selected),pd.DataFrame(choices)


def summarize(d,group):
    rows=[]
    for key,g in d.groupby(group,sort=False):
        y,z=g.truth.to_numpy(),g.pred.to_numpy()
        f,b,a,c,r=values(y,z)
        rows.append(dict(**dict(zip(group,key)),n=len(y),correct=a,accuracy=a/len(y),macro_f1=f,uar=b,
                         low_recall=r[0],mid_recall=r[1],high_recall=r[2],middle_correct=int(c[1,1]),middle_total=int(c[1].sum()),
                         cm=json.dumps(c.tolist()),majority=c.sum(1).max()/len(y)))
    return pd.DataFrame(rows)


def compare(pred):
    rows=[]
    for (scope,method,mode),a in pred.groupby(['scope','method','mode'],sort=False):
        b=a[a.stage.eq('従来LR・従来特徴')].set_index('person')
        for stage,z in a.groupby('stage',sort=False):
            z=z.set_index('person').loc[b.index];y=b.truth
            assert (z.truth==y).all()
            old=b.pred==y;new=z.pred==y
            ok=new&~old;bad=old&~new
            rows.append(dict(scope=scope,method=method,mode=mode,stage=stage,improved=int(ok.sum()),worsened=int(bad.sum()),
                             improved_ids=';'.join(b.index[ok]),worsened_ids=';'.join(b.index[bad]),
                             mid_rescued=int((ok&(y==1)).sum()),mid_lost=int((bad&(y==1)).sum())))
    return pd.DataFrame(rows)


def main(args):
    out=args.out
    if out.exists():raise FileExistsError(out)
    watch={p:sha(p) for p in INPUTS};start=time.monotonic()
    methods=list(METHODS) if args.methods=='all' else args.methods.split(',')
    opts=OPTIONS
    if args.fast:opts=tuple(o for o in OPTIONS if o[0]!='ExtraTrees')
    allp=np.arange(28)
    init(opts,methods)
    d=STUDY.d
    jobs=[('LOPO',allp[allp!=i].tolist(),[i]) for i in allp]
    if args.cross_cohort:jobs.append(('旧20→追加8',d.old.tolist(),d.new.tolist()))
    if args.pilot:jobs=jobs[:args.pilot]
    out.mkdir(parents=True,exist_ok=False)
    (out/'protocol.json').write_text(json.dumps(dict(methods=methods,models=opts,recipes=RECIPES,each_recipe_min_abs_spearman=.30,
        min_training_people_available='max(16, ceil(.7*n_training))',inter_feature_max_abs_rank_corr=.85,score_thresholds=EDGES,
        fusion_keeps_both_modalities=True,novel3_fallback='retain one legacy feature for any modality without eligible new candidates',
        stable_filter='same sign as pooled in each train cohort; at least five observed per cohort',
        selection='inner participant LOPO: highest macro-F1, then UAR, then correct, then fixed recipe and model order',
        score_label='recalibrated on each outer/inner training subset; all target modes separately',
        classifier_input='answer rows; 6 confidence-weighted probability/surrogate outputs, Score-Ridge uses mean predicted score',
        seed=SEED,out_of_cohort=args.cross_cohort,
        caveat='LOPO data and most feature definitions already explored; post-hoc fixed grids are exploratory; no independent confirmation'),
        ensure_ascii=False,indent=2))
    data=[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(opts,methods),mp_context=get_context('spawn')) as pool:
        q={pool.submit(outer,job):job for job in jobs}
        for j,f in enumerate(as_completed(q),1):
            key=q[f]
            res=f.result()
            data.append(res)
            fdir=out/'folds';fdir.mkdir(exist_ok=True)
            slug='cross' if key[0]!='LOPO' else f'{key[2][0]+1:02d}'
            for i,frame in enumerate(res):
                write(fdir,f'{slug}_{i}.csv',frame)
            print(f'finished {j}/{len(jobs)} {slug}: {time.monotonic()-start:.1f}s',flush=True)
    assert all(sha(p)==h for p,h in watch.items())
    fixed,inner,pred,ch=(pd.concat([d[i] for d in data],ignore_index=True).sort_values('scope') for i in range(4))
    sm=summarize(pred,['scope','method','mode','stage']); fs=summarize(fixed,['scope','method','mode','recipe','classifier','param'])
    for name,value in [('内側評価全結果.csv',inner),('選定と特徴相関.csv',ch),('被験者別_選定あり.csv',pred),
                       ('被験者別_固定全条件.csv',fixed),('LOPO_選定結果.csv',sm),('固定条件_探索値.csv',fs),
                       ('従来との差_被験者対応.csv',compare(pred))]:
        write(out,name,value)
    if not args.pilot:
        check=pd.read_csv(HERE/'paper_scoring_alternatives_lopo/LOPO評価結果.csv')
        for r in sm[(sm.scope=='LOPO')&sm.stage.eq('従来LR・従来特徴')].itertuples():
            src=check[(check.scope=='train27_only')&(check.method==r.method)&
                      (check.model==dict(text='text',audio='audio3',fusion='fusion3')[r.mode])].iloc[0]
            assert r.cm==src.confusion_matrix,(r.method,r.mode,r.cm,src.confusion_matrix)
    (out/'実行検証.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,outer_jobs=len(jobs),checked_hashes=len(watch),
        historical_confusion_matrix_matches=not bool(args.pilot),outer_and_inner_person_disjoint=True,
        selected_metrics_rows=len(sm),fixed_candidates=len(fs)),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=lambda x: __import__('pathlib').Path(x).resolve(),default=DIR)
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--methods',default='all')
    p.add_argument('--cross-cohort',action='store_true')
    p.add_argument('--pilot',type=int,default=0)
    p.add_argument('--fast',action='store_true')
    main(p.parse_args())
