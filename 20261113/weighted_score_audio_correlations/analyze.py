"""Person-level correlations against difficulty-weighted scores; no source writes."""
from pathlib import Path
import os,sys,json,time,argparse
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr,t as student_t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import importlib.util
_spec=importlib.util.spec_from_file_location('local_reextraction',Path(__file__).with_name('extract.py'))
e=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(e)
DATA=e.OUT;OUT=DATA;ROOT=e.ROOT;F=list(e.FEATURES);SEED=20261113
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':10})

def bh(p):
    p=np.asarray(p,float);out=np.full(p.shape,np.nan);ok=np.flatnonzero(np.isfinite(p))
    order=ok[np.argsort(p[ok])];n=len(order)
    if n:out[order]=np.minimum(1,np.minimum.accumulate((p[order]*n/np.arange(1,n+1))[::-1])[::-1])
    return out

def corr(x,y,min_n=6):
    x=np.asarray(x,float);y=np.asarray(y,float);good=np.isfinite(x)&np.isfinite(y);x=x[good];y=y[good]
    if len(x)<min_n or np.ptp(x)==0 or np.ptp(y)==0:return np.nan
    return float(spearmanr(x,y).statistic)

def inference(x,y,seed):
    good=np.isfinite(x)&np.isfinite(y);x=np.asarray(x)[good];y=np.asarray(y)[good];n=len(x);r=corr(x,y)
    out=dict(n=n,rho=r,p_permutation=np.nan,ci_low=np.nan,ci_high=np.nan,loo_min=np.nan,loo_max=np.nan,loo_sign_fraction=np.nan)
    if not np.isfinite(r):return out
    rng=np.random.default_rng(seed);xr=rankdata(x);yr=rankdata(y);xr-=xr.mean();yr-=yr.mean()
    yp=np.array([rng.permutation(yr) for _ in range(9999)])
    rp=yp@xr/np.sqrt(np.dot(xr,xr)*np.dot(yr,yr))
    out['p_permutation']=(1+np.sum(np.abs(rp)>=abs(r)-1e-12))/10000
    ix=rng.integers(0,n,(4000,n));xb=rankdata(x[ix],axis=1);yb=rankdata(y[ix],axis=1)
    xb-=xb.mean(axis=1,keepdims=True);yb-=yb.mean(axis=1,keepdims=True)
    den=np.sqrt((xb*xb).sum(axis=1)*(yb*yb).sum(axis=1));rb=np.divide((xb*yb).sum(axis=1),den,out=np.full(4000,np.nan),where=den>0)
    out['ci_low'],out['ci_high']=np.nanpercentile(rb,[2.5,97.5])
    loo=np.array([corr(np.delete(x,j),np.delete(y,j),min_n=3) for j in range(n)])
    out.update(loo_min=np.nanmin(loo),loo_max=np.nanmax(loo),loo_sign_fraction=float(np.mean(np.sign(loo)==np.sign(r))))
    return out

def partial(x,y,controls):
    good=np.isfinite(x)&np.isfinite(y)&np.isfinite(controls).all(axis=1);n=int(good.sum());k=controls.shape[1]
    if n<k+6 or np.ptp(x[good])==0:return np.nan,np.nan,n
    X=np.column_stack([np.ones(n),rankdata(controls[good],axis=0)])
    a=rankdata(x[good]);b=rankdata(y[good]);a-=X@np.linalg.lstsq(X,a,rcond=None)[0];b-=X@np.linalg.lstsq(X,b,rcond=None)[0]
    r=float(np.corrcoef(a,b)[0,1]);df=n-np.linalg.matrix_rank(X)-1
    p=float(2*student_t.sf(abs(r)*np.sqrt(df/max(1-r*r,1e-15)),df))
    return r,p,n

def aggregate(answer,baseline,labels):
    # Baseline floor is fixed from unlabeled old20 values; no target-based tuning.
    old=labels.loc[labels.cohort=='old20','participant_id'];floors={}
    rows=[]
    for f in F:
        forms=['raw'] if f in e.PROXY else ['raw','relative']
        if f not in e.PROXY:
            v=baseline.loc[old,f].abs();floors[f]=max(float(v.median())*.1,.001) if v.notna().any() else .001
        for form in forms:
            vals=answer[f].to_numpy(float)
            if form=='relative':
                b=answer.participant_id.map(baseline[f]).to_numpy(float)
                vals=(vals-b)/(abs(b)+floors[f])
            d=pd.DataFrame(dict(participant_id=answer.participant_id,question_id=answer.question_id,value=vals))
            agg=d.groupby('participant_id').value.agg(['mean','median','count']).reindex(labels.participant_id)
            for pid,r in agg.iterrows():
                rows.append(dict(participant_id=pid,feature=f,form=form,value=r['mean'] if r['count']>=3 else np.nan,
                                 median=r['median'] if r['count']>=3 else np.nan,valid_answers=int(r['count']),
                                 complete6=r['mean'] if r['count']==6 else np.nan))
    return pd.DataFrame(rows),floors

def mdtable(df,columns):
    a=df[columns].copy()
    for c in a:
        if pd.api.types.is_float_dtype(a[c]):a[c]=a[c].map(lambda v:f'{v:.3f}' if np.isfinite(v) else '—')
    return '| '+' | '.join(a.columns)+' |\n|'+'|'.join(['---']*len(a.columns))+'|\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in a.itertuples(index=False,name=None))

def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--output-subdir',default='');args=parser.parse_args()
    if args.output_subdir:
        assert Path(args.output_subdir).name==args.output_subdir and args.output_subdir not in ['.','..']
        OUT=DATA/args.output_subdir;OUT.mkdir(exist_ok=False);e.OUT=OUT
    started=time.monotonic()
    scoresource=ROOT/'20261112/item_difficulty_weighting/再採点_全28名.csv';scorehash=e.sha(scoresource)
    d=pd.read_csv(scoresource).drop(columns=['参加者ID']);labels=d[['participant_id','cohort','再採点点数','元点数']].copy()
    assert len(labels)==28 and labels.participant_id.is_unique
    rec=pd.read_csv(DATA/'recording_features_196.csv').set_index('recording')
    mp=pd.read_csv(ROOT/'20261028/extended_vad_search/recording_map.csv')
    answer=mp[['participant_id','question_id','answer']].merge(rec,left_on='answer',right_index=True,validate='many_to_one')
    assert len(answer)==168 and not answer[['participant_id','question_id']].duplicated().any()
    baseline=mp[['participant_id','baseline']].drop_duplicates().merge(rec,left_on='baseline',right_index=True,validate='one_to_one').set_index('participant_id')
    assert len(baseline)==28
    # Verify the freshly re-extracted original3 exactly against the unchanged RMS cache.
    a=e.module('verify_old_vad',ROOT/'20261029/six_step_diagnostics/analyze.py');a.r.init();cached,_=a.r.features(a.WIN)
    delta=float(np.max(np.abs(cached-rec.loc[range(196),['onset','run_mean','ratio']].to_numpy())))
    assert delta<1e-10,delta
    e.jsonnew('analysis_protocol.json',dict(seed=SEED,permutations=9999,bootstrap_repeats=4000,min_valid_answers=3,
        primary_family='All28 all56 raw/relative tests BH together; subgroup BH within each56-test family',
        ci='Ordinary subject bootstrap percentile95%; exploratory marginal, not simultaneous CIs',
        sensitivity='Median6 and complete6; partial rank correlation cohort and cohort+log(mean answer span), not causal adjustment',
        rank='Absolute Spearman magnitude; no redefinition of score, no classification/feature selection by target',
        trusted_candidate='Exploratory flag: all28 n>=20, abs(rho)>=.4, q<.05, CI excludes0 and same sign in old20 andnew8',
        source_score_sha256=scorehash,existing_feature_max_abs_difference=delta))
    person,floors=aggregate(answer,baseline,labels);person=person.merge(labels,on='participant_id',validate='many_to_one')
    e.csvnew('answer_features_168.csv',answer.drop(columns='answer'));e.csvnew('baseline_features_28.csv',baseline.reset_index().drop(columns='baseline'))
    e.csvnew('participant_feature_values.csv',person);e.jsonnew('baseline_floors.json',floors)
    results=[];groups=[('all28',person),('old20',person[person.cohort=='old20']),('new8',person[person.cohort=='new8'])]
    for gi,(group,df) in enumerate(groups):
        for j,((f,form),g) in enumerate(df.groupby(['feature','form'],sort=True)):
            g=g.sort_values('participant_id');x=g.value.to_numpy();y=g['再採点点数'].to_numpy()
            stats=inference(x,y,SEED+gi*1000+j)
            row=dict(group=group,feature=f,form=form,name_ja=e.FEATURES[f][0],family=e.FEATURES[f][1],**stats)
            row.update(rho_original=corr(x,g['元点数']),rho_median=corr(g['median'],y),rho_complete6=corr(g.complete6,y),
                       persons_complete6=int(g.complete6.notna().sum()),min_answers=int(g.valid_answers.min()))
            results.append(row)
        print('CORRELATIONS',group,'done',round(time.monotonic()-started,1),flush=True)
    res=pd.DataFrame(results);res['q_bh']=np.nan
    for group in ['all28','old20','new8']:
        ix=res.group==group;res.loc[ix,'q_bh']=bh(res.loc[ix,'p_permutation'])
    # Controls: one value per person; the same six questions already balanced across persons.
    spans=answer.groupby('participant_id').span.mean()
    controls=[]
    for (f,form),g in person.groupby(['feature','form']):
        g=g.sort_values('participant_id');cohort=(g.cohort=='new8').to_numpy(float);length=np.log(g.participant_id.map(spans).to_numpy())
        for name,c in [('cohort',cohort[:,None]),('cohort_logspan',np.column_stack([cohort,length]))]:
            rr,pp,nn=partial(g.value.to_numpy(),g['再採点点数'].to_numpy(),c)
            controls.append(dict(feature=f,form=form,control=name,rho_partial=rr,p_approx=pp,n=nn))
    pc=pd.DataFrame(controls);e.csvnew('partial_rank_sensitivity.csv',pc)
    mainres=res[res.group=='all28'].copy();old=res[res.group=='old20'].set_index(['feature','form']);new=res[res.group=='new8'].set_index(['feature','form'])
    mainres['rho_old20']=[old.loc[(r.feature,r.form),'rho'] for r in mainres.itertuples()]
    mainres['rho_new8']=[new.loc[(r.feature,r.form),'rho'] for r in mainres.itertuples()]
    mainres['same_sign']=np.sign(mainres.rho)==np.sign(mainres.rho_old20)
    mainres['same_sign']&=np.sign(mainres.rho)==np.sign(mainres.rho_new8)
    mainres['candidate']=(mainres.n>=20)&(abs(mainres.rho)>=.4)&(mainres.q_bh<.05)&(mainres.ci_low*mainres.ci_high>0)&mainres.same_sign
    e.csvnew('correlations_all_groups.csv',res);e.csvnew('primary_all28_ranked.csv',mainres.assign(abs_rho=abs(mainres.rho)).sort_values('abs_rho',ascending=False))
    for group in ['all28','old20','new8']:
        top=res[(res.group==group)&(res.form=='raw')&~res.feature.isin(e.PROXY)].copy()
        top=top.assign(abs_rho=abs(top.rho)).sort_values('abs_rho',ascending=False).head(10)
        e.csvnew(f'top10_raw_{group}.csv',top)
    # VAD sensitivity is a comparison, never a new winner search.
    sensitivity=[]
    sr=pd.read_csv(DATA/'sensitivity_recording_features.csv')
    for setting,s in [('winner_frozen',rec.reset_index()),*list(sr.groupby('setting'))]:
        s=s.set_index('recording')
        aa=mp[['participant_id','question_id','answer']].merge(s,left_on='answer',right_index=True)
        bb=mp[['participant_id','baseline']].drop_duplicates().merge(s,left_on='baseline',right_index=True).set_index('participant_id')
        for f in ['onset','run_mean','ratio','pause_mean']:
            oldp=labels.loc[labels.cohort=='old20','participant_id'];floor=max(.001,.1*bb.loc[oldp,f].abs().median())
            for form in ['raw','relative']:
                v=aa[f] if form=='raw' else (aa[f]-aa.participant_id.map(bb[f]))/(aa.participant_id.map(bb[f]).abs()+floor)
                vv=pd.DataFrame({'participant_id':aa.participant_id,'v':v}).groupby('participant_id').v.agg(['mean','count'])
                vv.loc[vv['count']<3,'mean']=np.nan
                for group,pop in [('all28',labels),('old20',labels[labels.cohort=='old20']),('new8',labels[labels.cohort=='new8'])]:
                    x=pop.participant_id.map(vv['mean']).to_numpy();y=pop['再採点点数'].to_numpy()
                    sensitivity.append(dict(setting=setting,feature=f,form=form,group=group,rho=corr(x,y),n=int(np.isfinite(x).sum())))
    sens=pd.DataFrame(sensitivity);e.csvnew('vad_correlation_sensitivity.csv',sens)
    rawwide=person[person.form=='raw'].pivot(index='participant_id',columns='feature',values='value')
    e.csvnew('feature_pairwise_spearman.csv',rawwide.corr(method='spearman').reset_index())
    # Figures: raw and relative are separate measurements, not independent replications.
    top=mainres[(mainres.form=='raw')&~mainres.feature.isin(e.PROXY)].assign(mag=lambda z:abs(z.rho)).nlargest(10,'mag').iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,6.5),layout='constrained');yy=np.arange(len(top))
    ax.errorbar(top.rho,yy,xerr=np.vstack([np.maximum(0,top.rho-top.ci_low),np.maximum(0,top.ci_high-top.rho)]),fmt='o',color='#2166ac',capsize=3)
    ax.set_yticks(yy,[r.name_ja+f'（n={r.n}）'+(' *' if r.q_bh<.05 else '') for r in top.itertuples()]);ax.axvline(0,color='gray',lw=1)
    ax.set(xlim=(-1.02,1.02),xlabel='再採点得点とのSpearman順位相関係数（補正前）',title='28名：音声特徴と再採点得点の関係')
    fig.supxlabel('6回答の平均を1人1点として評価。線：被験者ブートストラップ95%区間\n*：56比較のBH補正 q < .05。順位は絶対値順。',fontsize=9)
    savefig(fig,'図1_28名_相関上位10特徴')
    keys=top.feature.tolist()[::-1];mat=np.array([[res[(res.group==g)&(res.form=='raw')].set_index('feature').loc[f,'rho'] for g in ['old20','new8','all28']] for f in keys])
    fig,ax=plt.subplots(figsize=(7.2,7),layout='constrained');im=ax.imshow(mat,vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto')
    ax.set_xticks(range(3),['旧20名','追加8名','全28名']);ax.set_yticks(range(10),[e.FEATURES[f][0] for f in keys])
    for i in range(10):
        for j in range(3):ax.text(j,i,f'{mat[i,j]:.3f}',ha='center',va='center',color='white' if abs(mat[i,j])>.55 else 'black')
    ax.set_title('被験者群による相関係数の比較（補正前）');fig.colorbar(im,ax=ax,label='Spearman ρ');fig.supxlabel('各群内で6回答を平均。上位10特徴は全28名から選出。追加8名は探索済み。\n長いポーズ後特徴の有効人数：旧19名・追加6名・全25名。他は全員。',fontsize=9)
    savefig(fig,'図2_旧20名_追加8名_相関比較')
    scatterkeys=['run_mean','ratio','onset'];fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,f in zip(axes,scatterkeys):
        g=person[(person.form=='raw')&(person.feature==f)]
        for group,color in [('old20','#2166ac'),('new8','#b35806')]:
            z=g[g.cohort==group];ax.scatter(z.value,z['再採点点数'],label='旧20名' if group=='old20' else '追加8名',color=color)
        r=mainres[(mainres.feature==f)&(mainres.form=='raw')].iloc[0]
        ax.set(xlabel=f'{e.FEATURES[f][0]}（{e.FEATURES[f][2]}）',ylabel='再採点得点（100点満点）',title=f'n={r.n}, ρ={r.rho:.3f}, q={r.q_bh:.3f}')
    axes[0].legend();fig.suptitle('従来の3特徴と再採点得点：1点＝1被験者、6回答平均、補正前')
    savefig(fig,'図3_従来3特徴_散布図')
    summarize(res,mainres,pc,sens,person,labels,delta)
    # Final read-only verification, including the previous protected-file manifest.
    manifest=pd.read_csv(ROOT/'20261112/hierarchical_class_granularity/protected_before.csv');bad=[];missing=[]
    for r in manifest.itertuples():
        p=Path(r.path)
        if not p.exists():missing.append(str(p))
        elif e.sha(p)!=r.sha256:bad.append(str(p))
    assert scorehash==e.sha(scoresource)
    e.jsonnew('validation.json',dict(persons=28,answers=168,recordings=196,tests_per_group=56,
        original3_max_abs_error=delta,score_source_unchanged=True,protected_files_checked=len(manifest),
        protected_files_different=bad,protected_files_missing=missing,
        p_bounds_valid=bool(res.p_permutation.dropna().between(0,1).all()),q_bounds_valid=bool(res.q_bh.dropna().between(0,1).all()),
        runtime_seconds=time.monotonic()-started))
    print('COMPLETE',round(time.monotonic()-started,1),'protected_changed',len(bad),'missing',len(missing),flush=True)

def savefig(fig,name):
    for ext in ['png','pdf']:
        p=e.exclusive(f'{name}.{ext}');fig.savefig(p,dpi=300,bbox_inches='tight')
    plt.close(fig)

def summarize(res,primary,partial,sensitivity,person,labels,delta):
    cols=['name_ja','form','n','rho','p_permutation','q_bh','ci_low','ci_high','rho_old20','rho_new8']
    ranked=primary.assign(mag=abs(primary.rho)).sort_values('mag',ascending=False)
    top=ranked[ranked.form=='raw'].head(10)
    candidates=ranked[ranked.candidate]
    originalrho=corr(labels['元点数'],labels['再採点点数'])
    statements=[]
    for f in ['run_mean','ratio','onset','pause_mean']:
        row=[]
        for form in ['raw','relative']:
            z=primary[(primary.feature==f)&(primary.form==form)].iloc[0]
            row.append(f'{"補正前" if form=="raw" else "基準音声補正後"} ρ={z.rho:.3f}, q={z.q_bh:.3f}（旧20名 {z.rho_old20:.3f}、追加8名 {z.rho_new8:.3f}）')
        statements.append('- '+e.FEATURES[f][0]+'：'+'／'.join(row)+'。')
    sd=sensitivity[(sensitivity.form=='raw')&(sensitivity.group=='all28')].pivot(index='feature',columns='setting',values='rho').reset_index()
    sd['feature']=sd.feature.map(lambda f:e.FEATURES[f][0])
    detailed=[]
    for f in ['run_mean','run_median','post2_speech_ratio']:
        r=primary[(primary.feature==f)&(primary.form=='raw')].iloc[0]
        pr=partial[(partial.feature==f)&(partial.form=='raw')&(partial.control=='cohort_logspan')].iloc[0]
        detailed.append(f'- {r.name_ja}：1人ずつ除いてもρ={r.loo_min:.3f}～{r.loo_max:.3f}で正方向を維持。6回答の中央値集約ではρ={r.rho_median:.3f}、群と回答区間長を調整した偏相関は{pr.rho_partial:.3f}。')
    txt=f'''# 再採点得点と音声特徴量の相関検証

## 先に結論：何を明らかにしたか

**目的**：難しいペーパーテスト設問の正解を高く評価する再採点得点と、回答時の発話・ポーズ・声の変動に関連があるかを確かめた。3クラスのラベルではなく、100点満点の連続得点を使った。

**方法**：元音声196件（28名×回答6件＋基準音声1件）を再読み込みし、時間・ポーズ・韻律・音響26特徴、文字起こし補助4特徴を再抽出した。6回答を平均して1人1点にまとめ、Spearman順位相関、9,999回の被験者単位置換検定、4,000回の被験者ブートストラップ95%区間を求めた。補正前30特徴と基準音声補正後26特徴の計56比較についてBH法で多重比較補正した。

**結果**：全28名の56比較のうち、BH補正q<.05は{int((primary.q_bh<.05).sum())}比較であった。下記は従来の主要特徴の結果である。

{chr(10).join(statements)}

**解釈**：相関が確認された特徴は、今回の再採点得点と結び付く「候補」であり、理解度の原因・独立した測定尺度と認定したわけではない。旧20名・追加8名の両群で同方向か、基準音声補正やポーズ定義の変更でも維持するかを併せて判断する。追加8名は少数かつ既に探索済みであり、独立した再現確認ではない。今回は分類器の学習・精度探索は行っていない。

**実用上の優先順位**：次の分類検証では、まず「補正前の平均連続発話時間」を比較の基準にする。その上で「連続発話時間中央値」「長いポーズ後2秒の活動割合」に追加的な利点があるかを調べる。最大連続発話時間は追加8名で相関が小さく、音量はマイク距離や録音ゲインの交絡が大きいため、いずれも高相関だけでは主要指標に採用しない。基準音声で補正すれば必ず良くなるわけではなく、平均連続発話時間の追加8名の相関は0.595から−0.048へ変わった。内部発話割合とポーズ平均は、今回の全28名では強い根拠が得られていない。

## 1. データと再採点の定義

- 正式採点は `テスト採点.xlsx` の「★考慮無し」。今回の得点は既存の `20261112/item_difficulty_weighting/再採点_全28名.csv` をそのまま読み、再採点・クラス境界を変更していない。
- 各設問について正解者数cから平滑化正答率 p=(c+1)/(28+2)、重みw=1/pを計算し、25問の配点合計が100点になるよう正規化した既存得点である。全28名から決めた探索的な難易度重みであり、IRTで検証した潜在能力得点ではない。
- 元得点と再採点得点の順位相関は{originalrho:.3f}。重み付けしても大半の得点順位は近い。重み付けの妥当性自体を今回証明したものではない。
- 得点は被験者単位なので、168回答を168人として検定せず、28名（旧20名・追加8名）として分析した。全員が同じ6問に回答しているため設問構成は同じ。

## 2. 候補の選定理由と再抽出手順

候補は結果を見る前に `protocol.json` に固定した。これまでのコードで計測可能な特徴から、答え始めるまでの待ち、発話の長さと区切り、説明途中のポーズ、話速、声の高さ・音量の変動を候補とした。音響のスペクトル変化量・重心・ゼロ交差率は、声質や録音条件の影響も大きい探索的対照である。全てが理解度に有効と分かっているわけではない。

1. `librosa.load` で16 kHz・モノラルへ変換し、フレームの秒数を全録音でそろえた。ノイズ除去・波形の時間切詰めは行わない。
2. RMSエネルギーVADを既存設定に固定。32 ms窓・10 ms刻み、閾値=max(q10+0.425×(q90−q10), 最大dB−25)+1。80 ms未満の活動を除き、その後200 ms未満の内部の間を結合する。この設定は過去に分類精度で探索された設定であり、真の発声を最も正確に捉えると確認した設定ではない。
3. 発話・ポーズの区間統計を既存関数で再計算。発声前と終了後の間は内部ポーズから除いた。ポーズがない録音のポーズ平均は0ではなく欠測とした。短い回答でも測定対象があれば含める。
4. F0は `librosa.pyin`（60–500 Hz、128 ms窓、32 ms刻み）で再推定した。平均・標準偏差・変動係数を有声推定フレームから算出し、F0変化量は時間的に隣接する有声フレーム間のみを使用した。性差・声質の影響は残り、窓幅が長いため短い抑揚の変化は捉えきれない。
5. スペクトル指標はSTFTを用い、音量差を抑えるためスペクトルをL2正規化して隣接差を計算した。音量はRMSのdBであり、校正された音圧レベルではない。
6. 話速・調音速度・フィラー・隣接同一語繰り返しは、既存の文字起こしとSudachi辞書読みを補助に計算した。意味内容の正誤は入力していない。ただしASRの省略・誤変換があり、真のモーラ数やフィラー回数を聴取確認したものではない。基準音声の文字起こしがないため、この4特徴には基準音声補正を行わない。

先行研究は時間・ピッチ・音量を発話の確信度の手掛かりとして扱っているが、確信度と理解度は同じではない。今回の候補選定の参考であり、知識の有無を保証する根拠とはしない：[Pon-Barry & Shieber, 2009](https://aclanthology.org/N09-2027/)。回答の待ち時間やためらいについても、内容検索・説明計画・自己呈示等を区別する必要がある：[Smith & Clark, 1993](https://web.stanford.edu/~clark/1990s/Smith.Clark.93.pdf)。

## 3. 基準音声補正と集計

補正前は各回答の測定値xを使用。補正後は同じ人の基準音声の値bに対し `(x−b)/(|b|+ε)` を使用した。ε=max(旧20名の|b|中央値×0.1, 0.001) を特徴ごとに固定した。0除算や非常に小さい基準値による過大な相対変化を抑える目的であり、得点を見てεを調整していない。実値は `baseline_floors.json` に保存した。ただし完全にゼロの基準や外れた基準値の影響は残り得る。

6回答の算術平均を主分析とした。特徴ごとに測定可能な回答が3件以上ある人を含め、少ない場合はその特徴のみ欠測とした。中央値集約と6回答すべて測れた人だけの分析も併記した。欠測を0で埋めたり、問題のある人を全特徴から除いたりしていない。

## 4. 全28名：補正前の上位10特徴

絶対相関係数の大きい順。負値は「得点が高いほど特徴値が小さい」。下記には文字起こし補助特徴も候補に含む。図1は音声のみ26特徴から上位10を表示している。

{mdtable(top,cols)}

補正前と補正後を合わせた全56比較は `primary_all28_ranked.csv`、旧20名・追加8名を含む全結果は `correlations_all_groups.csv`。各群の音声のみ・補正前上位10は `top10_raw_*.csv` に保存した。

## 5. 候補の頑健性

便宜的な有力候補フラグは、全28名でn≥20、|ρ|≥.4、q<.05、95%区間が0をまたがず、旧20名・追加8名も同方向と定義した。これは事前に置いた探索上の目安であり、指標の妥当性や未知者での分類改善の認定基準ではない。

{mdtable(candidates,cols) if len(candidates) else 'この目安を全て満たす候補はなかった。'}

各特徴には、1人ずつ除いたときの相関範囲、中央値集約の相関、6回答すべて測れた人の相関、元得点との相関を保存した。群差だけで相関が出ていないか、回答が長い人の影響でないかを点検するため、群とlog(6回答の平均区間長)を順位残差化した偏相関も `partial_rank_sensitivity.csv` に保存した。回答長は理解度の結果でもあり得るため、統制後の値を因果効果とは解釈しない。偏相関p値はt近似の補助値で、主結論には用いない。

### 個別に確認できたこと

{chr(10).join(detailed)}

- 長いポーズ後2秒の活動割合は、1秒以上の内部ポーズ終了から2秒の間に活動していた比率を計算し、対象ポーズ間→回答間の順に平均したもの。ポーズがない回答、末尾まで2秒確保できないポーズは測定対象外。3回答以上で測れた25名を主分析に含めたが、6回答すべて測れたのは12名で、その12名のみではρ=0.580であった。全28名を同一条件で測れた特徴ではないことに注意する。
- この特徴と平均連続発話時間自体の相関はρ=0.789。共通情報も大きいため「平均連続発話時間とは別の独立した理解度指標」とはまだ言えない。ポーズ後に活動が続くことは確認できるが、そのポーズが説明の計画か知識検索かという原因は特定できない。
- 追加8名では、どの56比較もBH補正q<.05に達していない。相関の方向がそろう候補はあっても、8名で統計的な再現が確認できたとは書けない。
- 平均連続発話時間と元得点の相関は、全28名0.702、旧20名0.724、追加8名0.932だった。再採点後は順に0.643、0.672、0.595となった。特に追加8名では重み付けによる得点順位の変化に影響されており、以前の非常に高い相関をそのまま引用してはいけない。

## 6. VAD定義を変えた感度分析（全28名、補正前）

従来設定と固定設定、固定設定の結合する間だけを350 msに変えた設定を比較した。ここで相関の良い条件を新たに採用してはいない。

{mdtable(sd,['feature','legacy','winner_frozen','gap035'])}

数学的にも、結合後の活動合計をS、内部ポーズ合計をP、ポーズ回数をNとすると、平均連続発話時間=S/(N+1)、内部発話割合=S/(S+P)、内部ポーズ平均=P/N（N>0）である。同じ区間情報に依存するため、3特徴の相関がそれぞれ高くても独立した3つの根拠とはみなせない。特徴間のSpearman相関行列も出力した。

## 7. 研究として言えること・次の検証

- 今回の得点との関連の強さ、旧群・追加群での方向、補正や区切り定義への依存性を数値として確認できた。
- 相関だけでは、理解が発話を変えたのか、記憶・説明能力・話し方・録音条件が影響したのかを分離できない。発声待ち時間は最初の5秒をカットした録音開始が起点であり、真の質問終了後潜時ではない。息・笑い・物音の誤検出も残る。
- フィラー・言い直しの転記近似は、旧群・追加群のASR転記の違いと混同し得る。真の回数が重要なら逐語転記・区間の監査が必要。
- 相関候補の採否は次に、被験者分離の学習側だけで特徴を選び、テキスト単独へ音声を追加して改善するか、改善人数・悪化人数を確認する。高相関でも他の特徴と情報が重複すれば精度は上がらない。
- 重み自体も全28名の正答表から作ったため、今回の相関はこの28名に対する探索結果。新規データには配点・抽出・補正条件を固定して適用する。

## 8. 再実行と成果物

依存：numpy、pandas、scipy、librosa、matplotlib、SudachiPyと既存辞書。外部API、DB接続、新しい文字起こしは不要。既存のVAD・時間統計・転記特徴関数を読み取り専用で再利用した。元音声・得点・既存スクリプトには書き込まない。既存3特徴との再抽出値の最大絶対差は{delta:.3g}。

実行（出力済みの同名ファイルは安全のため上書き拒否。再実行する場合は出力ファイルを別途保全し、新しい実験ディレクトリを用意する）：

```bash
./rakuten-env/bin/python -B 20261113/weighted_score_audio_correlations/extract.py --workers 12
./rakuten-env/bin/python -B 20261113/weighted_score_audio_correlations/analyze.py
```

図1：全28名の相関上位10特徴と95%区間。図2：旧20名・追加8名・全28名の同一特徴の比較。図3：従来3特徴の散布図。PNGと印刷向けPDFを出力。
'''
    e.mdnew('再採点得点_音声特徴相関_検証報告.md',txt)

if __name__=='__main__':main()
