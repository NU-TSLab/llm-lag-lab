"""Descriptive, ordinal, comparator and sensitivity analyses for the protocol."""
import argparse
from itertools import combinations
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from run_models import (HERE,SRC,D,IDS,Y,S,N,PS,SEED,LABEL,FEATURES,MODELS,LOPO_TR,
                        prep,fit,predict,assess,correction,bh,to_csv,to_json,aggregate)

COHORT=D.cohort.to_numpy()[::6]

def point_scores(x,z):
    return float(np.sign(z[:,None]-x[None,:]).mean())

def contrasts(x,tag,levels,category,seed):
    rng=np.random.default_rng(seed); rec=[]
    for k in ['onset','run_mean']:
        v=x[k].to_numpy()
        for f,g in combinations(levels,2):
            a=v[category==f];b=v[category==g]
            an=rng.integers(0,len(a),(10000,len(a)));bn=rng.integers(0,len(b),(10000,len(b)))
            d=np.sign(b[bn][:,:,None]-a[an][:,None,:]).mean((1,2)); lo,hi=np.quantile(d,[.025,.975])
            rec.append(dict(variable=tag,feature=k,group1=f,group2=g,n1=len(a),n2=len(b),
                            median1=np.median(a),median2=np.median(b),cliff_delta=point_scores(a,b),ci_low=lo,ci_high=hi,
                            p=mannwhitneyu(a,b,alternative='two-sided',method='asymptotic').pvalue,seed=seed))
    z=pd.DataFrame(rec);z['q']=bh(z.p);return z

def descriptive():
    x=pd.read_csv(HERE/'tables/oof_corrected_features.csv').groupby('participant_id',sort=False)[list(FEATURES[2:])].mean().loc[IDS]
    to_csv('person_oof_means.csv',x.assign(cohort=COHORT,truth=LABEL[Y]).reset_index())
    for method in ['spearman','pearson']:
        to_csv(f'audio3_{method}_matrix.csv',x.corr(method=method).rename_axis('feature').reset_index())
    rows=[]
    a=x.to_numpy()
    for j,k in enumerate(FEATURES[2:]):
        tx=np.c_[np.ones(N),np.delete(a,j,axis=1)]; y=a[:,j]
        fitted=tx@np.linalg.lstsq(tx,y,rcond=None)[0]
        r2=1.-np.sum((y-fitted)**2)/np.sum((y-y.mean())**2)
        rows.append(dict(feature=k,r_squared=r2,vif=1/(1-r2)))
    to_csv('audio3_vif.csv',rows)
    to_csv('class_cliff_delta.csv',contrasts(x,'written_class',list(LABEL),LABEL[Y],SEED+3))
    to_csv('cohort_cliff_delta.csv',contrasts(x,'cohort',['old20','new8','added4'],COHORT,SEED+4))
    stats=[]; cohort_pred=[]
    for group in ['old20','new8','added4']:
        for key in FEATURES[2:4]:
            z=x.loc[COHORT==group,key]
            stats.append(dict(cohort=group,feature=key,n=len(z),median=z.median(),q1=z.quantile(.25),q3=z.quantile(.75)))
    to_csv('cohort_feature_distributions.csv',stats)
    for i,tr in enumerate(LOPO_TR):
        # Predict collection group from two participant-mean features, no class inputs.
        val=correction(tr).reshape(N,6,3).mean(1)[:,:2]
        from sklearn.preprocessing import RobustScaler
        scaler=RobustScaler().fit(val[tr]); xb=scaler.transform(val)
        g=LogisticRegression(C=.1,penalty='l2',class_weight='balanced',max_iter=3000,random_state=42).fit(xb[tr],COHORT[tr])
        p=g.predict(xb[[i]])[0]
        maj=pd.Series(COHORT[tr]).value_counts().idxmax()
        cohort_pred.append(dict(participant_id=IDS[i],truth=COHORT[i],pred=p,correct=p==COHORT[i],majority_pred=maj,majority_correct=maj==COHORT[i]))
    to_csv('cohort_lopo.csv',cohort_pred)
    a=pd.read_csv(HERE/'tables/fold_predictions.csv',keep_default_na=False).query('model=="A"')
    z=a[a.truth=='中'].copy()
    z['boundary_distance']=np.minimum(abs(z.score-36),abs(z.score-56))
    v=z.boundary_distance.to_numpy(); correct=z.correct.to_numpy(); k=int(correct.sum())
    s=point_scores(v[correct],v[~correct]); perm=[]
    for c in combinations(range(len(v)),k):
        is_correct=np.isin(np.arange(len(v)),c)
        perm.append(point_scores(v[is_correct],v[~is_correct]))
    q=np.mean(np.abs(perm)>=abs(s)-1e-12)
    to_csv('mid_boundary_distance_rows.csv',z)
    to_json('mid_boundary_distance_test.json',dict(correct=k,incorrect=len(v)-k,median_correct=float(np.median(v[correct])),
        median_incorrect=float(np.median(v[~correct])),cliff_error_minus_correct=s,p=float(q),permutations=len(perm),
        within4_correct=int(sum(correct&(v<=4))),within4_incorrect=int(sum(~correct&(v<=4)))))

def ordinal_fit(x, y):
    """Multiclass proportional-odds with a shared slope and ordered cutpoints."""
    class_w=len(y)/(3*np.bincount(y,minlength=3))
    def f(z, x):
        lin=x@z[:-2]
        low=expit(z[-2]-lin); lm=expit(z[-2]+np.exp(z[-1])-lin)
        return np.c_[low,lm-low,1-lm]
    def loss(z):
        p=np.maximum(f(z,x)[np.arange(len(y)),y],1e-12)
        return -(class_w[y]*np.log(p)).sum()+.5/.1*(z[:-2]@z[:-2])
    res=minimize(loss,np.r_[np.zeros(x.shape[1]),-0.7,np.log(1.4)],method='L-BFGS-B',
                 bounds=[(None,None)]*x.shape[1]+[(-30,30),(-8,4)],options={'ftol':1e-12,'gtol':1e-7,'maxiter':1000})
    if not res.success: raise RuntimeError(res.message)
    return f,res.x

def ordinal():
    rows=[]; comp=[]; coef=[]
    for name,cols in [(m,MODELS[m]) for m in ('A','B')]:
        make=[]
        for i,tr in enumerate(LOPO_TR):
            x,_,_=prep(tr)
            calc,z=ordinal_fit(x[tr][:,:,cols].reshape(-1,len(cols)),np.repeat(Y[tr],6))
            q=calc(z,x[i][:,cols]); assert np.isfinite(q).all() and np.allclose(q.sum(1),1) and q.min() >= 0
            p,w=aggregate(q);make.append(p.argmax())
            rows.append(dict(model=name,participant_id=IDS[i],truth=LABEL[Y[i]],prediction=LABEL[p.argmax()],p_low=p[0],p_mid=p[1],p_high=p[2]))
            coef.append(dict(model=name,participant_id=IDS[i],cut1=z[-2],cut2=z[-2]+np.exp(z[-1]),**{FEATURES[k]:z[j] for j,k in enumerate(cols)}))
        rec=assess(name+'_ordinal',np.array(make)); comp.append(rec)
    to_csv('ordinal_predictions.csv',rows);to_csv('ordinal_comparison.csv',comp);to_csv('ordinal_coefficients.csv',coef)

def sensitivity():
    rows=[]; details=[]
    for center in ['legacy','all','none']:
        for name in ['A','audio3']:
            ans=[]
            for i,tr in enumerate(LOPO_TR):
                x,_,_=prep(tr,center=center); cols=MODELS[name]
                p=predict(fit(x,tr,cols),x,i,cols)[0]
                details.append(dict(center=center,model=name,participant_id=IDS[i],cohort=COHORT[i],truth=LABEL[Y[i]],pred=LABEL[p.argmax()],correct=p.argmax()==Y[i],
                                    p_low=p[0],p_mid=p[1],p_high=p[2]))
                ans.append(p.argmax())
            rec=assess(name,np.array(ans))
            rows.append(dict(center=center,**rec,**{c+'_correct':int(sum((Y==ans)&(COHORT==c))) for c in ['old20','new8','added4']}))
    to_csv('centering_sensitivity.csv',rows);to_csv('centering_predictions.csv',details)

def comparator():
    z=pd.read_csv(HERE/'tables/duration_activity_chars.csv')
    a=z[z.question_id!='normal'][['duration','activity','asr_chars']].to_numpy()
    assert len(a)==192
    b=z[z.question_id=='normal'].set_index('participant_id').loc[IDS,['duration','activity']].to_numpy()
    b=np.repeat(b,6,axis=0)
    rows=[]; details=[]
    for k,name in enumerate(['duration','activity','asr_chars']):
        for kind in (['raw','baseline_corrected'] if k<2 else ['raw']):
            preds=[]
            for i,tr in enumerate(LOPO_TR):
                rs=a[:,k:k+1].copy()
                if kind=='baseline_corrected':
                    rs=correction(tr,rs,b[:,k:k+1])
                x,_,_=prep(tr,extra=rs); p=predict(fit(x,tr,(0,)),x,i,(0,))[0]
                preds.append(p.argmax())
                details.append(dict(model=name,kind=kind,participant_id=IDS[i],pred=LABEL[p.argmax()],truth=LABEL[Y[i]],
                                    p_low=p[0],p_mid=p[1],p_high=p[2]))
            rows.append(dict(kind=kind,missing=int(np.sum(~np.isfinite(a[:,k]))),**assess(name,np.array(preds))))
    to_csv('quantity_single_feature.csv',rows);to_csv('quantity_predictions.csv',details)

def charts():
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from lopo32_figures import plot_style
    plot_style();colors=['#267da0','#ae7020','#7355a5']
    fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
    z=pd.read_csv(SRC/'all_feature_subsets/subset_metrics.csv').query('n_people==32 and subset=="all"')
    bins=z.correct.value_counts().sort_index()
    ax.bar(bins.index,bins,color='#9db2c3',width=.8)
    for k,v in [(26,'A：26名'),(25,'B：25名')]:
        ax.annotate(v,(k,bins[k]),(k,bins.max()+1+(k-25)*1.15),ha='center',arrowprops=dict(arrowstyle='->',color='#344860'))
    ax.set(xlabel='32名LOPOの正解人数',ylabel='特徴量の組合せ数',title='全31組合せの正解人数｜固定36／56点、探索的',
           ylim=(0,bins.max()+3.4),xticks=range(int(bins.index.min()),27))
    fig.savefig(HERE/'figures/feature_subset_distribution.png',dpi=175);plt.close(fig)
    to_csv('feature_subset_distribution.csv',bins.rename_axis('correct').reset_index(name='number_of_subsets'))
    to_json('feature_subset_neighbors.json',dict(within_1_including_A=int(z.correct.between(25,27).sum()),within_1_excluding_A=int(z.correct.between(25,27).sum()-1)))
    x,_,_=prep(PS); mod=fit(x,PS,MODELS['A'])
    a=correction(PS).reshape(N,6,3).mean(1)[:,:2]
    tmp=correction(PS)
    ctr=np.median(tmp,axis=0)[:2]; from sklearn.preprocessing import RobustScaler
    scale=RobustScaler().fit(tmp).scale_[:2]
    np.testing.assert_allclose(x[:,:,2:4].mean(1),(a-ctr)/scale)
    r=pd.read_csv(HERE/'tables/fold_predictions.csv').query('model=="A"').set_index('participant_id').loc[IDS]
    pad=np.maximum(np.ptp(a,axis=0)*.16,.04)
    u,v=np.meshgrid(*(np.linspace(low,high,320) for low,high in zip(a.min(0)-pad,a.max(0)+pad)))
    cats=mod.predict((np.c_[u.ravel(),v.ravel()]-ctr)/scale).reshape(u.shape)
    fig,ax=plt.subplots(figsize=(8.7,6),layout='constrained')
    ax.contourf(u,v,cats,levels=[-.5,.5,1.5,2.5],cmap=ListedColormap(colors),alpha=.13)
    for i,pos in enumerate(a):
        ok=bool(r.correct.iloc[i]);c=colors[Y[i]]
        ax.scatter(*pos,marker='o' if ok else 'X',s=56 if ok else 83,c=c,edgecolors='white',linewidths=.55,zorder=4)
        if not ok:ax.annotate(IDS[i],pos,xytext=(4,7 if i%2==0 else -12),textcoords='offset points',fontsize=8,color='#202632')
    ax.legend(handles=[Line2D([0],[0],marker='o',color=c,linestyle='None',label=f'筆記：{l}') for c,l in zip(colors,LABEL)]+
              [Line2D([0],[0],marker='X',color='#252525',linestyle='None',label='LOPO誤分類')],loc='upper left',ncol=2)
    ax.set(xlabel='発声待ち時間：補正後の6回答平均',ylabel='平均連続発話時間：補正後の6回答平均',
           title='候補Aの2特徴｜32名の分布（背景は全員学習の仮想決定領域）')
    fig.savefig(HERE/'figures/A_decision_regions.png',dpi=175);plt.close(fig)
    to_csv('decision_plot_points.csv',pd.DataFrame(a,columns=['onset_mean','run_mean']).assign(participant_id=IDS,truth=LABEL[Y],lopo_correct=r.correct.to_numpy()))
    fg,axes=plt.subplots(1,2,figsize=(9.7,4.4),layout='constrained')
    ptab=pd.read_csv(HERE/'tables/person_oof_means.csv')
    for j,key in enumerate(['onset','run_mean']):
        ax=axes[j]; values=[ptab.loc[ptab.cohort==c,key].to_numpy() for c in ['old20','new8','added4']]
        ax.boxplot(values,showfliers=False); 
        for i,vv in enumerate(values,1):
            ax.scatter(i+np.linspace(-.09,.09,len(vv)),np.sort(vv),s=21,alpha=.75,color=colors[i-1],zorder=5)
        ax.set_xticks([1,2,3],['旧20','追加8','新規4']);ax.axhline(0,color='#a6afb7',lw=.7)
        ax.set(title=['発声待ち時間','平均連続発話時間'][j],ylabel='評価foldでの補正値：6回答平均')
    fg.suptitle('収集群ごとの分布（点は被験者、箱は四分位範囲）')
    fg.savefig(HERE/'figures/cohort_distributions.png',dpi=175);plt.close(fg)

def vad_chart():
    from matplotlib import pyplot as plt
    from lopo32_figures import plot_style
    plot_style()
    z=pd.read_csv(HERE/'tables/vad243_a_vs_audio3.csv')
    good=z[z.valid]; counts=good.delta.value_counts().sort_index()
    fig,ax=plt.subplots(figsize=(8,4.25),layout='constrained')
    ax.bar(counts.index,counts,color=[('#af6771' if v<0 else '#349384' if v>0 else '#8e9cad') for v in counts.index],width=.8)
    ax.set(title='VAD周辺243条件｜候補A－従来音声3特徴の正解人数差',
           xlabel='正解人数の差（右：Aが多い）',ylabel='設定数',xticks=list(counts.index))
    fig.savefig(HERE/'figures/vad243_comparison.png',dpi=175);plt.close(fig)
    to_json('vad243_summary.json',dict(total=len(z),valid=len(good),wins=int(sum(good.delta>0)),ties=int(sum(good.delta==0)),
        defeats=int(sum(good.delta<0)),diff_min=int(good.delta.min()),diff_max=int(good.delta.max()),
        a_correct_min=int(good.a_correct.min()),a_correct_max=int(good.a_correct.max()),
        ref_correct_min=int(good.ref_correct.min()),ref_correct_max=int(good.ref_correct.max())))

def attribution_tables():
    z=pd.read_csv(HERE/'tables/shapley_exact.csv')
    group=['participant_id','pair','model','truth','rival']
    base=z.drop_duplicates(group+['question_id']).groupby(group,sort=False).agg(
        median_reference_margin=('baseline_per_answer','sum'),observed_margin=('observed_margin','first'))
    contrib=z.pivot_table(index=group,columns='feature',values='shapley',aggfunc='sum',sort=False)
    res=base.join(contrib)
    np.testing.assert_allclose(res[contrib.columns].sum(axis=1)+res.median_reference_margin,res.observed_margin,atol=1e-12,rtol=0)
    cases=pd.read_csv(HERE/'tables/prediction_changes.csv')[['participant_id','pair','outcome']]
    to_csv('shapley_person_comparison.csv',res.reset_index().merge(cases,on=['participant_id','pair']))
    rows=[]
    for m in ('A','B'):
        t=pd.read_csv(HERE/'tables'/f'{m}_common_coefficient_deltas.csv')
        t=t.groupby(['cls','feature'])[['coef_reference','coef_candidate','delta']].agg(['median','min','max'])
        t.columns=['_'.join(k) for k in t.columns]
        rows.append(t.reset_index().assign(pair=m))
    to_csv('coefficient_change_summary.csv',pd.concat(rows))

def detail_chart():
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from lopo32_figures import plot_style
    plot_style()
    z=pd.read_csv(HERE/'tables/decision_plot_points.csv').set_index('participant_id').loc[IDS]
    t=correction(PS)
    from sklearn.preprocessing import RobustScaler
    scaler=RobustScaler().fit(t)
    x,_,_=prep(PS)
    m=fit(x,PS,MODELS['A'])
    col=['#267da0','#ae7020','#7355a5']
    fig,axs=plt.subplots(1,2,figsize=(12,5.2),layout='constrained',sharey=True,gridspec_kw={'width_ratios':[1,1]})
    offsets={'P002':(12,-34),'P016':(42,5),'P025':(-28,22),'P026':(-30,-18),'P023':(20,20),'P021':(7,12)}
    for j,ax in enumerate(axs):
        lo=z.onset_mean.min()-.5; hi=z.onset_mean.max()+5
        zl=z.run_mean.min()-.05; zh=z.run_mean.max()+.07
        lim=(lo,hi) if j==0 else (lo-1,13)
        g,h=np.meshgrid(np.linspace(*lim,400),np.linspace(zl,zh,370))
        cc=m.predict((np.c_[g.ravel(),h.ravel()]-scaler.center_[:2])/scaler.scale_[:2]).reshape(g.shape)
        ax.contourf(g,h,cc,levels=[-.5,.5,1.5,2.5],cmap=ListedColormap(col),alpha=.14)
        for i,(pid,row) in enumerate(z.iterrows()):
            a,b=row.onset_mean,row.run_mean
            if not lim[0]<=a<=lim[1]:continue
            ax.scatter(a,b,marker='o' if row.lopo_correct else 'X',s=58 if row.lopo_correct else 75,color=col[Y[i]],edgecolor='white',linewidth=.5,zorder=3)
            if not row.lopo_correct and ((j==0 and a>13) or j==1):
                ax.annotate(pid,(a,b),xytext=offsets.get(pid,(7,10)),textcoords='offset points',ha='center',fontsize=9,
                            arrowprops=dict(arrowstyle='-',lw=.65,color='#4b4c53'),bbox=dict(fc='white',ec='none',alpha=.82,pad=1.7))
        ax.set(xlim=lim,ylim=(zl,zh),xlabel='発声待ち時間：補正後の6回答平均',title='32名全体' if j==0 else '重なりの多い範囲を拡大')
    axs[0].set_ylabel('平均連続発話時間：補正後の6回答平均')
    axs[0].legend(handles=[Line2D([0],[0],marker='o',color=c,linestyle='None',label=f'筆記：{l}') for c,l in zip(col,LABEL)]+
                [Line2D([0],[0],marker='X',color='#202635',linestyle='None',label='LOPO誤分類')],loc='upper right',ncol=2)
    fig.suptitle('候補A：筆記ラベルと判定の違い｜背景は全32名学習の仮想決定領域')
    with (HERE/'figures/A_decision_regions_detail.png').open('xb') as file:fig.savefig(file,dpi=170,format='png')
    plt.close(fig)

if __name__=='__main__':
    choose={f.__name__:f for f in [descriptive,ordinal,sensitivity,comparator,charts,vad_chart,attribution_tables,detail_chart]}
    p=argparse.ArgumentParser();p.add_argument('stages',nargs='+',choices=choose);args=p.parse_args()
    assert (HERE/'tables/replay_check.json').exists()
    for name in args.stages:
        tic=time.monotonic();choose[name]();print(name,'seconds',round(time.monotonic()-tic,3),flush=True)
