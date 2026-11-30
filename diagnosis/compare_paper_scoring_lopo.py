"""Evaluate paper scoring alternatives on the same 28-person frozen-feature LOPO."""
import ast
import json
from pathlib import Path

from run import Data, ex, np, pd, write
from scipy.optimize import brentq, check_grad, minimize
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
import warnings

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT/'20261112/item_difficulty_weighting'
OUT = HERE/'paper_scoring_alternatives_lopo'
METHODS = {
    'uniform':'均一4点',
    'inverse':'逆数配点（前回）',
    'blend':'均一と逆数の半々',
    'linear':'不正解率で加点',
    'tier':'易・標準・難の3段階',
    'discr':'不正解率＋識別力',
    'irt':'正則化2PL IRT（参考）',
}
MODELS = dict(text='テキストのみ', audio3='音声のみ', fusion3='テキスト＋音声')
LABELS = ['低','中','高']
EDGES = [36.,56.]


def item_weights(x):
    n,k = x.shape
    p=(x.sum(0)+1)/(n+2)
    r=np.zeros(k)
    for j in range(k):
        rest=x.sum(1)-x[:,j]
        if x[:,j].std() and rest.std():
            r[j]=np.corrcoef(x[:,j],rest)[0,1]
    def norm(w):
        return 100*w/np.sum(w)
    uniform=np.full(k,100/k)
    inverse=norm(1/p)
    vals=dict(uniform=uniform,inverse=inverse,blend=(uniform+inverse)/2,
              linear=norm(2-p),tier=norm(np.where(p<1/3,5,np.where(p>=2/3,3,4))),
              discr=norm((2-p)*(1+.5*r)))
    assert all(np.isclose(w.sum(),100) and (w>0).all() for w in vals.values())
    return vals,p,r


def irt_obj(q,x):
    n,k=x.shape
    theta,b,la=q[:n],q[n:n+k],q[n+k:]
    a=np.exp(la)
    z=(theta[:,None]-b)*a
    e=expit(z)-x
    loss=(np.logaddexp(0,z)-x*z).sum()+.5*(theta@theta+(b@b)/1.5**2+(la@la)/.4**2)
    grad=np.r_[(e*a).sum(1)+theta,-(e*a).sum(0)+b/1.5**2,(e*z).sum(0)+la/.4**2]
    return loss,grad


def irt_fit(x):
    n,k=x.shape
    p=(x.sum(0)+1)/(n+2)
    bounds=[(-6,6)]*n+[(-4,4)]*k+[(np.log(.35),np.log(3.))]*k
    res=minimize(irt_obj,np.r_[np.zeros(n),np.log((1-p)/p),np.zeros(k)],args=(x,),
                 jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':2500,'ftol':1e-13,'gtol':1e-7})
    assert res.success, res.message
    return np.exp(res.x[n+k:]),res.x[n:n+k],res.nit


def irt_score(x,a,b):
    theta=np.array([brentq(lambda t: t+np.dot(a,expit(a*(t-b))-bits),-20,20,xtol=1e-12) for bits in x])
    return 100*expit(a*(theta[:,None]-b)).mean(1),theta


def calibrate(x,ref):
    vals,p,r=item_weights(x[ref])
    a,b,nit=irt_fit(x[ref])
    scores={m:x@w for m,w in vals.items()}
    scores['irt'],theta=irt_score(x,a,b)
    # Avoid a floating-point error at exact mathematical boundary values.
    labels={m:np.searchsorted(EDGES,np.round(s,10),side='right') for m,s in scores.items()}
    return scores,labels,vals,p,r,a,b,nit,theta


def case(d,tables,train,te,labels):
    tr=d.rows(train)
    tt=d.person_rows[te]
    y=labels[d.who[tr]]
    support=np.bincount(y,minlength=3)
    present=np.flatnonzero(support)
    weight=len(tr)/(len(present)*support[y])
    for m,mat in tables.items():
        p=np.zeros((len(tt),3))
        if len(present)==1:
            p[:,present[0]]=1
        else:
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter('always',ConvergenceWarning)
                clf=ex.classifier(.1,None).fit(mat[tr],y,sample_weight=weight)
            assert not any(issubclass(r.category,ConvergenceWarning) for r in rec)
            p[:,clf.classes_]=clf.predict_proba(mat[tt])
        q=ex.pool(p,[0,1,2])['three']
        yield m,q,support//6


def describe(vals,truth,base_s,base_y):
    q1,q3=np.quantile(vals,[.25,.75])
    return dict(minimum=vals.min(),q1=q1,median=np.median(vals),q3=q3,maximum=vals.max(),
                mean=vals.mean(),sd=vals.std(ddof=1),iqr=q3-q1,
                low=int(sum(truth==0)),mid=int(sum(truth==1)),high=int(sum(truth==2)),
                changed_vs_uniform=int(sum(truth!=base_y)),
                spearman_vs_uniform=float(spearmanr(vals,base_s).statistic))


def summarize(pred,base_y):
    out=[]
    for (scope,kind,model),g in pred.groupby(['scope','method','model'],sort=False):
        y=g.truth.to_numpy(); z=g.pred.to_numpy()
        assert len(g)==28
        cm=np.bincount(3*y+z,minlength=9).reshape(3,3)
        n=cm.sum(1)
        rec=np.divide(cm.diagonal(),n,out=np.full(3,np.nan),where=n>0)
        out.append(dict(scope=scope,method=kind,model=model,
                        correct=int(cm.trace()),accuracy=cm.trace()/28,
                        majority_rate=n.max()/28,train_majority_accuracy=(g.train_majority==y).mean(),
                        macro_f1=f1_score(y,z,average='macro',labels=[0,1,2],zero_division=0),
                        mid_correct=int(cm[1,1]),mid_n=int(n[1]),mid_recall=rec[1],
                        low_recall=rec[0],high_recall=rec[2],missing_class_folds=int(g.true_class_missing_train.sum()),
                        weighted_prediction_matches_uniform_truth=int(sum(z==base_y)),
                        confusion_matrix=json.dumps(cm.tolist())))
    return pd.DataFrame(out)


def draw(out,score_rows):
    from make_weekly_progress_figures import BLUE, INK, MUTED, TEAL, WHITE, line, plt
    f=plt.figure(figsize=(13.33,7.5),facecolor=WHITE)
    line(f,.055,.943,'筆記テスト25問・被験者28名',12,TEAL,'bold')
    line(f,.055,.865,'配点を変えると、得点の分布はどう変わるか',24,INK,'bold')
    line(f,.055,.795,'点は被験者1名。横棒は中央値。全28名の正誤から各方式を決めた場合。',13,MUTED)
    ax=f.add_axes([.1,.24,.86,.50])
    ax.axhspan(0,36,color='#eff4fa');ax.axhspan(36,56,color='#eaf5ef');ax.axhspan(56,100,color='#faf4ed')
    for edge in EDGES:
        ax.axhline(edge,color=MUTED,ls='--',linewidth=1)
    data=score_rows[score_rows.scope.eq('all28_fixed')]
    rng=np.random.default_rng(20261130)
    for i, (k,lbl) in enumerate(METHODS.items()):
        a=data.loc[data.method.eq(k),'score'].to_numpy()
        ax.scatter(i+rng.uniform(-.17,.17,len(a)),a,c=BLUE,s=27,alpha=.65,zorder=3)
        ax.plot([i-.25,i+.25],[np.median(a)]*2,lw=2.4,color=INK,zorder=4)
    ax.set(xlim=(-.5,6.5),ylim=(0,100),ylabel='得点（0～100）',
           xticks=np.arange(len(METHODS)),xticklabels=['均一4点','逆数配点','半々配点','不正解率','3段階','識別力込み','2PL IRT\n（参考）'],
           yticks=[0,20,36,56,80,100])
    ax.tick_params(length=0,labelsize=11,pad=6,labelcolor=MUTED)
    ax.spines[['right','top']].set_visible(False)
    line(f,.055,.118,'破線は36点と56点。IRTは正答確率から求めた期待得点で、他方式の配点合計とは異なる。',11,MUTED)
    f.savefig(out/'再採点方式別の得点分布.png',dpi=220,facecolor=WHITE)
    f.savefig(out/'再採点方式別の得点分布.pdf',facecolor=WHITE)
    plt.close(f)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    d=Data()
    x=pd.read_csv(SOURCE/'正誤行列_匿名.csv').set_index('participant_id').loc[d.ids].to_numpy(dtype=float)
    assert x.shape==(28,25) and set(x.ravel())=={0.,1.}
    assert np.array_equal(x.sum(1)*4,d.scores)
    rng=np.random.default_rng(20261130)
    err=check_grad(lambda q:irt_obj(q,x[:8,:7])[0],lambda q:irt_obj(q,x[:8,:7])[1],rng.normal(0,.2,22))
    assert err<1e-4
    ids=np.arange(len(x))
    global_result=calibrate(x,ids)
    gv,gy,w,pp,rr,aa,bb,nit,theta=global_result
    prior_scores=pd.read_csv(SOURCE/'再採点_全28名.csv').set_index('participant_id').loc[d.ids]
    assert np.allclose(gv['inverse'],prior_scores['再採点点数'])
    item_rows=[dict(item=j+1,correct=int(x[:,j].sum()),smoothed_correct_rate=pp[j],corrected_item_total_r=rr[j],
                    irt_a=aa[j],irt_b=bb[j],**{method:z[j] for method,z in w.items()}) for j in range(25)]
    detail=[]; all_scores=[]; checks=[]
    heldout={m:np.empty(28) for m in METHODS}
    heldout_label={m:np.empty(28,dtype=int) for m in METHODS}
    for te in ids:
        tr=ids[ids!=te]
        tv,ty,lw,lp,lr,la,lb,li,lt=calibrate(x,tr)
        if te in [0,13,27]:
            modified=x.copy();modified[te]=1-modified[te]
            _,_,mw,mp,mr,ma,mb,_,_=calibrate(modified,tr)
            assert np.allclose(mp,lp) and np.allclose(mr,lr) and np.allclose(ma,la) and np.allclose(mb,lb)
            assert all(np.allclose(mw[k],lw[k]) for k in lw)
        tables={m:d.matrix(tuple(tr.tolist()),fam) for m,fam in zip(MODELS,['text','audio','fusion'])}
        for m in METHODS:
            heldout[m][te]=tv[m][te];heldout_label[m][te]=ty[m][te]
        for scope, vals, labels in [('all28_fixed',gv,gy),('train27_only',tv,ty)]:
            for kind in METHODS:
                truth=int(labels[kind][te])
                all_scores.append(dict(scope=scope,method=kind,participant_id=d.ids[te],score=vals[kind][te],
                                       label=LABELS[truth],label_code=truth,uniform_score=d.scores[te],
                                       label_changed=truth!=d.coarse[te]))
                for model,p,train_labels in case(d,tables,tr,te,labels[kind]):
                    detail.append(dict(scope=scope,method=kind,participant_id=d.ids[te],model=model,
                                       truth=truth,pred=int(p.argmax()),p_low=p[0],p_mid=p[1],p_high=p[2],
                                       train_low=train_labels[0],train_mid=train_labels[1],train_high=train_labels[2],
                                       train_majority=int(train_labels.argmax()),true_class_missing_train=train_labels[truth]==0))
        checks.append(dict(person=d.ids[te],irt_converged=True,irt_iterations=li))
        d.matrices.clear()
    pred=pd.DataFrame(detail); pts=pd.DataFrame(all_scores); sm=summarize(pred,d.coarse)
    saved=pd.read_csv(SOURCE/'metrics_final.csv').query("scope == 'LOPO28'")
    controls=[]
    for scope,method,legacy in [('all28_fixed','uniform','original'),('all28_fixed','inverse','weighted_all28'),
                                ('train27_only','inverse','weighted_train_only')]:
        for model in MODELS:
            row=sm[(sm.scope==scope)&(sm.method==method)&(sm.model==model)].iloc[0]
            v=saved[(saved.scheme==legacy)&(saved.model==model)].iloc[0]
            assert np.array_equal(ast.literal_eval(row.confusion_matrix),ast.literal_eval(v.cm))
            controls.append(f'{scope}/{method}/{model}')
    desc=[]
    for scope,ss,yy in [('all28_fixed',gv,gy),('train27_only',heldout,heldout_label)]:
        for m in METHODS:
            desc.append(dict(scope=scope,method=m,name=METHODS[m],**describe(ss[m],yy[m],d.scores,d.coarse),
                             changed_vs_all28_fixed=int(sum(yy[m]!=gy[m]))))
    OUT.mkdir(exist_ok=False)
    write(OUT,'得点分布の要約.csv',desc);write(OUT,'全28名の方式別得点.csv',pts)
    write(OUT,'LOPO評価結果.csv',sm);write(OUT,'LOPO被験者別予測.csv',pred)
    write(OUT,'問題別配点と識別力.csv',item_rows);write(OUT,'IRT学習確認.csv',checks)
    (OUT/'検証.json').write_text(json.dumps(dict(people=28,items=25,same_fold_and_features=True,split_scales_fit_train_only=True,
        grade_calibration=['all28_fixed (descriptive)','train27_only (strict)'],thresholds=[36,56],
        tier='p=(c+1)/(n+2); hard p < 1/3, easy p >= 2/3, else standard; weights 5/3/4',
        discriminator='(2-p)*(1+0.5*r); r is item-rest point-biserial, set to zero if constant',
        irt='regularized joint MAP 2PL; theta~N(0,1), b~N(0,1.5^2), log(a)~N(0,0.4^2); scaled expected proportion correct; not literal item weights',
        irt_gradient_error=err,irt_global_iterations=nit,matches_prior_confusion_matrices=controls,
        no_heldout_grade_calibration_leak_checked=['P001','P014','P028'],
        main_limit='No independent cohort; scoring definitions differ so classification accuracies are not comparisons against one fixed outcome.',
        methods=METHODS,models=MODELS),ensure_ascii=False,indent=2))
    draw(OUT,pts)
    print(pd.DataFrame(desc).round(3).to_string(index=False))
    print(sm[['scope','method','model','correct','macro_f1','mid_correct','mid_n','majority_rate']].round(3).to_string(index=False))


if __name__=='__main__':
    main()
