"""32-person exploratory checks. No re-transcription or online dependencies."""
from pathlib import Path
import os, sys, re, unicodedata, itertools
os.umask(0o077)
import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata, spearmanr, binomtest
import sklearn
from sklearn.metrics import f1_score
OUT=Path(__file__).resolve().parent
TAB=OUT/'tables'
TAB.mkdir(exist_ok=True)
A=OUT.parent
sys.path.insert(0,str(A/'20261221_seven'))
import models as m
from content import match_transcripts
from common import aggregate
def save(name,data):
    pd.DataFrame(data).to_csv(TAB/(name+'.csv'),index=False,encoding="utf-8-sig")
K='TLRPGD'
ids=np.array(m.IDS)
g=m.c.COHORT
y=m.Y
score=m.c.S
lab=m.c.LABEL
N=32
seed=20261222
rng=np.random.default_rng(seed)
boot=rng.integers(N,size=(10000,N))
print('Python',sys.version.split()[0],np.__version__,pd.__version__,scipy.__version__,sklearn.__version__)
src=A/'20261222_nine/tables'
d=pd.read_csv(src/'features.csv').assign(condition='main')
a,n=m.pairmat(d,K)
p=pd.read_csv(src/'predictions.csv').set_index(['mode','key']).sort_index()
ix=pd.MultiIndex.from_product([ids,[f'q{i}' for i in range(1,7)]])
def check(mode,key,pred):
    base=p.loc[(mode,key)].set_index('id',verify_integrity=True).loc[ids]
    err=np.max(abs(pred-base[m.PROB].to_numpy()))
    assert err<1e-10 and (lab[m.codes(pred,mode)]==base.pred).all() and (lab[y]==base.truth).all()
    return dict(mode=mode,key=key,max_err=err,correct=int((m.codes(pred,mode)==y).sum()))
gate=[check('text','text',m.Q)]
corr=[]
fixed={}
for i,tr in enumerate(m.LOPO_TR):
    assert set(tr)==set(range(N))-{i}
    mask=m.trainmask(tr)
    raw=m.corr(a,n,tr)
    corr.append(raw)
    xx=m.transform(raw,mask)[0]
    for k in (K,'T','L','TL',K[1:],K.replace('L','')):
        j=tuple(K.index(v) for v in k)
        fixed.setdefault(k,[]).append(m.fit_fold(xx,mask,[i],j)[0])
for k,z in fixed.items():
    for mode in m.modes:
        gate.append(check(mode,k,m.apply(np.array(z),mode)))
print('Gate',len(gate),max(v['max_err'] for v in gate))
save('replay',gate)
oof=np.vstack([c[i*6:i*6+6] for i,c in enumerate(corr)])
def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s) if unicodedata.category(c)[0] in 'LN')
decline=r'(?:わか(?:らない|んない|らん|んねえ|りません|らなかった|らなく|らないかもしれない|んないっす)|わすれ(?:ました|ちゃいました|た|てしまいました)|覚えて(?:いない|ない|ません|いません)|思い出せ(?:ない|ません)|知りません|出てこない)(?:です|っす|ね|なぁ|なあ)*'
filler=r'(?:えーっと|えーと|えっと|えー|ええと|うーん|あの|すいません|すみません|ごめんなさい|申し訳ないんですけど|ちょっと|そうですね|さあ|いや|ほか|これ(?:は)?|わかん|失礼します|以上で(?:す)?|はい|あ|うん)'
def flag(t):
    s=norm(t).replace('分か','わか').replace('分り','わかり').replace('分ん','わかん').replace('忘','わす')
    if not re.search(decline,s): return 0
    if re.fullmatch(filler+'*'+decline+'(?:'+filler+'|'+decline+')*',s):return 2
    return 1
def align(path):
    return pd.read_csv(path).set_index(['participant_id','question_id'],verify_integrity=True).loc[ix]
txt=align(A/'20261214_main_level_2/tables/original_features.csv')
votes=align(A/'20261215_fusion_main_level_2/tables/llm_answers.csv')
seven=m.get('seven').query('condition=="main"').set_index(['id','q'],verify_integrity=True).loc[ix]
np.testing.assert_allclose(seven[['T','L']],a[:,:2])
arr=[]
for i,pid,qq,asr,human in match_transcripts():
    assert ix[i]==(pid,qq)
    u=txt.iloc[i]
    t=human if u.source=='human' else asr
    assert norm(t) and u.source==('human' if g[i//6]=='old20' else 'ASR')
    arr.append(dict(id=pid,q=qq,cohort=g[i//6],score=score[i//6],truth=lab[y[i//6]],source=u.source,
        chars=len(norm(t)),asr_chars=len(norm(asr)),code=flag(t),asr_code=flag(asr),vote=lab[int(votes.iloc[i].pred)],
        sentence=u.sentence,vocab=u.vocab,T=a[i,0],L=a[i,1],Tc=oof[i,0],Lc=oof[i,1],
        duration=seven.duration.iloc[i],active=seven.active_seconds.iloc[i]))
ans=pd.DataFrame(arr)
assert len(ans)==192 and not ans.isna().any().any()
ans["type"]=ans.code.map({2:'辞退表現のみ',1:'その他の言及',0:'該当表現なし'})
ans['narrow']=(ans.code==2).astype(int)
ans['broad']=(ans.code>0).astype(int)
ans['asr']=(ans.asr_code==2).astype(int)
save('answers',ans)
print(pd.crosstab(ans.type,ans.vote))
print(pd.crosstab(ans.code,ans.asr_code))
person=ans.groupby("id",sort=False)[['sentence','vocab','T','L','Tc','Lc','duration','active','chars','asr_chars']].mean()
for key in ['narrow','broad','asr']:person[key]=ans.groupby('id')[key].sum()
person['score']=score
person['truth']=lab[y]
person['cohort']=g
save('people',person.reset_index())


def ci(a):
    return np.nanquantile(a,[.025,.975])
def signed(v):
    b=(v>0).sum(); c=(v<0).sum()
    return int(b),int(c),binomtest(int(b),int(b+c)).pvalue if b+c else 1
# Remove person means and question-by-version means (balanced panels).
def double(v,cohort):
    u=v-v.mean(1,keepdims=True)
    for j in np.unique(cohort):
        u[cohort==j]-=u[cohort==j].mean(0)
    return u
def fe(v,w):
    cohort=(g=='added4')
    def beta(i):
        f=double(v[i],cohort[i])
        h=double(w[i],cohort[i])
        return (f*h).sum()/(f*f).sum()
    return beta(np.arange(N)),*ci([beta(i) for i in boot])
summary=[];rel=[];diffs=[]
for key in ['narrow','broad','asr']:
    for name,x in ans.groupby(key):
        summary.append(dict(rule=key,flag=name,n=len(x),people=x.id.nunique(),mean=x['T'].mean(),
            median=x['T'].median(),q25=x['T'].quantile(.25),q75=x['T'].quantile(.75),
            short_le_1s=(x['T']<=1).sum(),long_ge_5s=(x['T']>=5).sum(),median_L=x.L.median()))
    pair=ans.groupby(['id',key])['T'].median().unstack().dropna()
    delta=(pair[1]-pair[0]).values
    pos,neg,pv=signed(delta)
    for pid,row in pair.iterrows():
        diffs.append([key,pid,row[0],row[1],row[1]-row[0]])
    b,ll,hh=fe(ans[key].values.reshape(N,6),a[:,0].reshape(N,6))
    rel.append(dict(rule=key,people=len(delta),longer=pos,shorter=neg,median_diff=np.median(delta),sign_p=pv,
                    adjusted_seconds=b,lo=ll,hi=hh))
save('wait_groups',summary);save('wait_paired',rel)
save('wait_people',pd.DataFrame(diffs,columns=['rule','id','other','refusal','diff']))
save('wait_classes',ans.groupby(['truth','type']).agg(n=('id','size'),people=('id','nunique'),median_T=('T','median'),median_L=('L','median')).reset_index())
# Bootstrap reranks people jointly on each draw.
def prho(matrix):
    z=rankdata(matrix,axis=1)
    z-=z.mean(1,keepdims=True)
    r=z[:,:,:2]
    if z.shape[2]>2:
        u=z[:,:,2:]
        r=r-u@(np.linalg.pinv(u)@r)
    den=np.sqrt((r[:,:,0]**2).sum(1)*(r[:,:,1]**2).sum(1))
    return (r[:,:,0]*r[:,:,1]).sum(1)/den
corrs=[]
def rank_check(k,h,control=()):
    mat=person[[k,h,*control]].to_numpy(float)
    r=prho(mat[None])[0]
    if not control:assert np.isclose(r,spearmanr(*mat.T).statistic)
    lo,hi=ci(prho(mat[boot]))
    raw=spearmanr(ans[k],ans[h]).statistic if not control and h in ['duration','active','chars','asr_chars'] else np.nan
    corrs.append(dict(x=k,z=h,control='+'.join(control),rho_people=r,lo=lo,hi=hi,rho_answers=raw))
for key in ['narrow','broad','asr']:
    for h in ['score','T','Tc']:rank_check(key,h)
for j in ['T','Tc']:
    rank_check(j,'score');rank_check(j,'score',['narrow'])
vol=['duration','active','chars']
for k in ['L','Lc']:
    for h in [*vol,'asr_chars','score']:rank_check(k,h)
    rank_check(k,'score',vol)
    rank_check(k,'score',vol+['narrow'])
    rank_check(k,'score',['duration','active','asr_chars'])
save('rank',corrs)
for name in ['wait_groups','wait_paired','wait_classes','rank']:
    print(pd.read_csv(TAB/(name+'.csv')).round(3).to_string(index=False))

def foldprobs(x,tr,i):
    mask=m.trainmask(tr)
    z=m.transform(x,mask)[0]
    return m.c.lr().fit(z[mask],m.TRUTH[mask]).predict_proba(z[i*6:i*6+6])
pools={}
answer_probs=[]
def pool(k,p):
    pools.setdefault(k,[]).append(p)
for i,tr in enumerate(m.LOPO_TR):
    h=corr[i]
    six=foldprobs(h,tr,i)
    now,weights=aggregate(six)
    np.testing.assert_allclose(now,fixed[K][i],atol=1e-10,rtol=0)
    for j,r in enumerate(six):
        answer_probs.append([ids[i],f'q{j+1}',*r,weights[j],lab[r.argmax()],ans.code[i*6+j]])
    for k in [K,'T','L',K[1:],K.replace('L',''),'TL']:pool(k,fixed[k][i])
    amount=ans[vol].to_numpy(float)
    for label,arr in [('amount',amount),('amount+L',np.c_[amount,h[:,1]])]:
        pool(label,aggregate(foldprobs(arr,tr,i))[0])
    for key in ['narrow','broad','asr']:
        flagvec=ans[key].values.astype(float)
        for kind,matrix in [('flag',flagvec[:,None]),('six+flag',np.c_[h,flagvec]),
                            ('noT+flag',np.c_[h[:,1:],flagvec]),('T+flag',np.c_[h[:,0],flagvec])]:
            pool(key+'_'+kind,aggregate(foldprobs(matrix,tr,i))[0])
        use=flagvec[i*6:i*6+6]==0
        pool(key+'_omit',aggregate(six[use])[0] if use.any() else now)
save('answer_predictions',pd.DataFrame(answer_probs,columns=['id','q','low','mid','high','weight','pred','code']))
metrics=[];preds=[];confusion=[];labels={}
def evaluate(k,mode,pred):
    code=m.codes(pred,mode)
    labels[k,mode]=code
    scoremat,cm=m.c.vals(y,code)
    assert np.isclose(scoremat['macro_f1'],f1_score(y,code,average='macro'))
    metrics.append(dict(name=k,mode=mode,**scoremat))
    for i in range(N):preds.append([k,mode,ids[i],lab[y[i]],lab[code[i]],*pred[i]])
    for t,j in np.ndindex(3,3):confusion.append([k,mode,lab[t],lab[j],cm[t,j]])
evaluate('text','text',m.Q)
for k,pp in pools.items():
    for mode in m.modes:evaluate(k,mode,m.apply(np.array(pp),mode))
save('metrics',metrics)
save('predictions',pd.DataFrame(preds,columns=['name','mode','id','truth','pred','low','mid','high']))
save('confusion',pd.DataFrame(confusion,columns=['name','mode','truth','pred','count']))
changes=[]
for mode in m.modes:
    for key in ['narrow','broad','asr']:
        tests=[(K,key+'_six+flag'),(K,key+'_omit'),(key+'_noT+flag',key+'_six+flag'),
               (key+'_flag',key+'_T+flag'),('T',key+'_T+flag')]
        if key=='narrow':tests.append(('amount','amount+L'))
        for before,after in tests:
            diff=(labels[after,mode]==y)*1-(labels[before,mode]==y)*1
            gain,loss,pval=signed(diff)
            lo,hi=ci(diff[boot].mean(1)*100)
            changes.append(dict(mode=mode,before=before,after=after,gain=gain,loss=loss,
                  gained=','.join(ids[diff>0]),lost=','.join(ids[diff<0]),diff_pp=diff.mean()*100,
                  low_pp=lo,high_pp=hi,p=pval))
chg=pd.DataFrame(changes)
sel=(chg.before==K)&(chg.after=='narrow_six+flag')
assert sel.sum()==2
chg.loc[sel,'holm']=m.holm(chg.loc[sel,'p'].to_numpy())
save('contrasts',chg)
print(pd.DataFrame(metrics).pivot(index='name',columns='mode',values='correct').to_string())
print(chg[sel].to_string(index=False))

def matched(frame,unit):
    x=frame[['sentence','vocab']].to_numpy(float)
    x=(x-x.mean(0))/x.std(0)
    options=[]
    for i,j in itertools.combinations(range(len(frame)),2):
        if frame.cohort[i]!=frame.cohort[j] or frame.truth[i]==frame.truth[j]:continue
        if unit=='answer' and frame.q[i]!=frame.q[j]:continue
        dist=np.linalg.norm(x[i]-x[j])
        if dist<=.5:options.append((dist,i,j))
    used=set();pairs=[]
    for dist,i,j in sorted(options):
        if i in used or j in used:continue
        used.update([i,j])
        if frame.score[i]>frame.score[j]:i,j=j,i
        row=dict(cohort=frame.cohort[i],distance=dist)
        if unit=='answer':row['q']=frame.q[i]
        for ix,suffix in [(i,'a'),(j,'b')]:
            for col in ['id','score','truth','sentence','vocab','T','L','Tc','Lc','chars','narrow']:
                row[col+'_'+suffix]=frame[col][ix]
            if unit=='person':
                for name,mode in [('text','text'),(K,'audio'),(K,'fusion80')]:
                    row[mode+'_'+suffix]=lab[labels[name,mode][ix]]
            else:
                assert tuple(answer_probs[ix][:2])==(frame.id[ix],frame.q[ix])
                row['text_vote_'+suffix]=frame.vote[ix]
                row['audio_answer_'+suffix]=answer_probs[ix][-2]
        row['higher_Tc']=int(frame.Tc[j]>frame.Tc[i]) if frame.truth[i]=='低' else np.nan
        row['higher_Lc']=int(frame.Lc[j]>frame.Lc[i]) if frame.truth[j]=='高' else np.nan
        pairs.append(row)
    out=pd.DataFrame(pairs)
    save('pairs_'+unit,out)
    print(unit,len(pairs),frame.id.loc[sorted(used)].nunique())
    if pairs:
        print(out[['higher_Tc','higher_Lc']].agg(['sum','count']))
        if unit=='person':
            for mode in ['text','audio','fusion80']:
                print(mode,sum((out[mode+'_'+s]==out['truth_'+s]).sum() for s in 'ab'))
matched(person.reset_index(),'person')
matched(ans,'answer')

assert np.array_equal(np.bincount(y),[12,9,11])
np.testing.assert_allclose(pd.DataFrame(answer_probs).groupby(0)[5].sum(),1)
np.testing.assert_allclose(np.array(preds,dtype=object)[:,5:].astype(float).sum(1),1)
np.testing.assert_allclose(np.stack([(ans.vote.to_numpy().reshape(N,6)==s).mean(1) for s in lab],1),m.Q)
view=person.reset_index()
view['T_reference']=n[::6,0]
view['L_reference']=n[::6,1]
for key,mode in labels:view[key+'_'+mode]=lab[labels[key,mode]]
save('cases',view)
for item in metrics:
    assert item['correct']==sum(r[-1] for r in confusion if r[:2]==[item['name'],item['mode']] and r[2]==r[3])
print('QA passed')

