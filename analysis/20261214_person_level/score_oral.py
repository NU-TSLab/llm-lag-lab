"""Analysis only after two independent blind oral-content ratings are available."""
from itertools import combinations
from pathlib import Path
import argparse
import importlib.util
import json
from person import OUT, CODE, IDS, Y, SEED, B, np, pd, lr, metric, LABEL, PROB, RobustScaler, require, pc_interval

def kappa(a,b):
    w=(np.arange(4)[:,None]-np.arange(4)[None,:])**2/9
    ix=(4*a+b).ravel()
    cm=np.bincount(ix,minlength=16).reshape(4,4)
    p=cm/cm.sum()
    ex=p.sum(1)@w@p.sum(0)
    return (1-(p*w).sum()/ex if ex>0 else float('nan')),cm

def plot_middle(fs,pp,ap,dest,dummy):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    fig,axs=plt.subplots(3,3,figsize=(12,8),sharex=True,sharey=True,layout='constrained')
    wc={'text':'#78529f','audio':'#017b80','early':'#be5326'}
    names={'text':'テキスト','audio':'音声','early':'統合'}
    cls={'低':0,'中':1.5,'高':3}
    people=fs[fs.truth.eq('中')].participant_id.unique()
    for p,ax in zip(people,axs.flat):
        z=fs[fs.participant_id.eq(p)]
        ax.bar(range(6),z.oral_mean,color='#dfe5ed',alpha=.85,label='口頭評点（2名の平均）')
        for j,m in enumerate(wc):
            a=ap[ap.participant_id.eq(p)&ap['mode'].eq(m)].sort_values('question_id')
            z0=pp[pp.participant_id.eq(p)&pp['mode'].eq(m)].prediction.iloc[0]
            ax.scatter(np.arange(6)+(j-1)*.17,a.answer_predicted.map(cls),s=22,color=wc[m],label=names[m])
            ax.text(.96,.95-j*.11,f'{names[m]}：{z0}',ha='right',va='top',transform=ax.transAxes,fontsize=8,color=wc[m])
        ax.set_title(p,loc='left',fontsize=10);ax.set_ylim(-.12,3.4);ax.set_yticks([0,1.5,3],['0 / 低','1.5 / 中','3 / 高'])
        ax.set_xticks(range(6),[f'q{x}' for x in range(1,7)])
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncols=4,frameon=False)
    fig.suptitle(('【架空の点数・動作確認用】' if dummy else '')+'筆記「中」9名：口頭評点と各回答の予測')
    with (dest/'paper_middle_oral_panels.png').open('xb') as f:fig.savefig(f,format='png',dpi=160)
    plt.close(fig)

def main():
    pa=argparse.ArgumentParser()
    for arg in ['rater-a','rater-b','output']:pa.add_argument('--'+arg,type=Path,required=True)
    pa.add_argument('--dummy',action='store_true')
    args=pa.parse_args()
    require()
    dest=args.output.resolve()
    if OUT not in dest.parents:pa.error('output must be a new directory under person_level output')
    if args.rater_a.resolve()==args.rater_b.resolve():pa.error('two independent ratings are required')
    is_dummy=[(OUT/'test_dummy') in x.resolve().parents for x in (dest,args.rater_a,args.rater_b)]
    if any(v!=args.dummy for v in is_dummy):pa.error('dummy and real data locations must remain separate; use --dummy')
    key=pd.read_csv(OUT/'private/score_key.csv')
    ix=list(key.clip_id)
    for label,path in [('score_a',args.rater_a),('score_b',args.rater_b)]:
        g=pd.read_csv(path,dtype=str).set_index('clip_id',verify_integrity=True)
        if set(g.index)!=set(ix) or g.loc[ix,'question_id'].tolist()!=key.question_id.tolist():pa.error('clip/question mismatch')
        if not args.dummy and g.get('note',pd.Series('',index=g.index)).str.contains('SYNTHETIC SOFTWARE TEST',na=False).any():
            pa.error('dummy rows not allowed as real input')
        score=g.loc[ix,'score'].str.strip()
        if not score.isin(['0','1','2','3']).all():pa.error(f'{label}: complete all 168 rows with integers 0–3; blank is not 0')
        key[label]=score.to_numpy(int)
    key=key.sort_values(['participant_id','question_id'])
    # This module reads fixed features/probabilities and does not itself write previous results.
    src=CODE.parent/'20261212_item_link/analyze.py'
    spec=importlib.util.spec_from_file_location('person_level_item_link',src)
    it=importlib.util.module_from_spec(spec);spec.loader.exec_module(it)
    _,fs,pp,ap,_=it.inputs(28)
    fs=fs.merge(key,on=['participant_id','question_id'],validate='one_to_one')
    fs['oral_mean']=(fs.score_a+fs.score_b)/2
    fs['theme_rate']=fs.oral_mean/3
    fs['paper_items']='oral_rater_average_not_paper'
    assert fs.participant_id.unique().tolist()==list(IDS[:28]) and len(fs)==168
    a,b=fs.score_a.to_numpy().reshape(28,6),fs.score_b.to_numpy().reshape(28,6)
    rg=np.random.default_rng(SEED+603)
    boot=rg.integers(28,size=(B,28))
    observed,cm=kappa(a,b); lo,hi=pc_interval(np.array([kappa(a[v],b[v])[0] for v in boot]))
    mix,delta=it.mixed(fs,boot)
    margins,by_person=it.margins(fs,ap,boot)
    disp,disp_cls,disp_test=it.sd_test(fs,rg)
    err,err_answers=it.diagnostic(fs,pp,ap)
    middle=pp[(pp['mode']=='audio')&(pp.truth=='中')][['participant_id','prediction']]
    z=fs.merge(middle,on='participant_id').merge(ap[ap['mode']=='audio'][['participant_id','question_id','weight','answer_predicted',*PROB]],
            on=['participant_id','question_id'],validate='one_to_one')
    z['oral_is_low']=z.oral_mean<=1
    z['mass_on_low']=z.weight*z.oral_is_low
    z['is_top_weight']=z.groupby('participant_id').weight.rank(ascending=False,method='first').eq(1)
    z['is_person_error']=z.prediction!='中'
    mid=z.groupby(['participant_id','prediction','is_person_error']).agg(
        oral_mean=('oral_mean','mean'),n_low_oral=('oral_is_low','sum'),weight_on_low_oral=('mass_on_low','sum')).reset_index()
    mid=mid.merge(z[z.is_top_weight][['participant_id','question_id','oral_mean','oral_is_low','weight','answer_predicted']],
                on='participant_id',validate='one_to_one',suffixes=('','_top_weight'))
    test=[]
    for f in ['oral_mean','n_low_oral','weight_on_low_oral','oral_mean_top_weight','oral_is_low']:
        v=mid[f].to_numpy(float); e=mid.is_person_error.to_numpy()
        t,h=v[e],v[~e];d=t.mean()-h.mean()
        boots=t[rg.integers(len(t),size=(B,len(t)))].mean(1)-h[rg.integers(len(h),size=(B,len(h)))].mean(1)
        null=[]
        for j in combinations(range(len(v)),len(t)):
            jf=np.isin(np.arange(len(v)),j); null.append(v[jf].mean()-v[~jf].mean())
        a0,a1=pc_interval(boots)
        test.append(dict(measure=f,n_error=len(t),n_correct=len(h),error_group_mean=t.mean(),correct_group_mean=h.mean(),
              difference=d,ci_low=a0,ci_high=a1,p_exact=np.mean(abs(np.array(null))>=abs(d)-1e-12)))
    test=pd.DataFrame(test);test['q']=it.bh(test.p_exact)
    totals=fs.groupby('participant_id',sort=False).oral_mean.sum().to_numpy()
    rows=[]
    for i,p in enumerate(IDS[:28]):
        tr=np.delete(np.arange(28),i); x=totals[:,None]
        s=RobustScaler().fit(x[tr])
        prob=lr().fit(s.transform(x[tr]),Y[tr]).predict_proba(s.transform(x[i:i+1]))[0]
        rows.append(dict(participant_id=p,truth=int(Y[i]),pred=int(prob.argmax()),oral_total=float(totals[i]),**dict(zip(PROB,prob))))
    totals=pd.DataFrame(rows); measures,cm_tot=metric(totals.truth,totals.pred)
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    tbl={'rating_confusion':pd.DataFrame(cm,columns=[f'raterB_{i}' for i in range(4)]).assign(raterA=np.arange(4)),
         'mixed':mix,'raw_vs_corrected':delta,'margin_correlations':margins,'margin_per_person':by_person,
         'oral_dispersion_person':disp,'oral_dispersion_class':disp_cls,'oral_dispersion_tests':disp_test,
         'paper_middle_audio_errors':err,'paper_middle_audio_error_answers':err_answers,
         'paper_middle_oral_rating':mid,'paper_middle_oral_answer_details':z,'paper_middle_oral_group_tests':test,
         'oral_total_lopo_predictions':totals,'oral_total_lopo_confusion':pd.DataFrame(cm_tot,index=LABEL,columns=LABEL).reset_index(names='truth')}
    for name,d in tbl.items():
        d.assign(synthetic_test=args.dummy).to_csv(dest/f'{name}.csv',index=False,encoding='utf-8-sig',mode='x')
    plot_middle(fs,pp,ap,dest,args.dummy)
    with (dest/'results.json').open('x',encoding='utf-8') as fh:
        json.dump(dict(synthetic_test=args.dummy,n_ratings=len(fs)*2,n_people=28,n_answers=168,seed=SEED+603,
                quadratic_weighted_kappa=observed,kappa_bootstrap_ci=[lo,hi],oral_total_lopo=measures,
                oral_total_is_not_mathematical_upper_bound=True),fh,ensure_ascii=False,indent=2,
                default=lambda v:v.item() if isinstance(v,np.generic) else str(v))

if __name__=='__main__':main()
