from lab import H,read,grid
import numpy as np, pandas as pd,json
def save(name,rows):
    pd.DataFrame(rows).to_csv(H/(name+'.csv'),index=False,mode='x',encoding='utf-8-sig')
L=np.array(list('低中高'))
x=pd.DataFrame(read('20261214_main_level_2/tables/original_features.csv'))
t=pd.DataFrame(read('20261222_refusal_fluency/tables/answers.csv'))
ids=x.participant_id.unique()
assert len(ids)==32 and list(zip(x.participant_id,x.question_id))==[(i,'q'+str(j)) for i in ids for j in range(1,7)]
assert x.participant_id.equals(t.id) and x.question_id.equals(t.q)
pts=t.score.to_numpy(int)[::6];y=np.digitize(pts,[36,56])
assert np.array_equal(np.repeat(pts,6),t.score.to_numpy(int)) and np.array_equal(np.repeat(L[y],6),t.truth)
u=x[['sentence','vocab']].to_numpy(float)
s,v=np.rint(u.T*100).astype(int)
np.testing.assert_allclose(u,np.stack([s,v],1)/100,atol=1e-10)
np.testing.assert_allclose(u,t[['sentence','vocab']].to_numpy(float))
w=6*s+4*v
def answers(z):
    if len(z)==4:
        a,b,c,d=z
        return np.where((s<=a)&(v<=b),0,np.where((s>c)|(v>=d),2,1))
    return np.digitize(w,z)
def vote(a):
    a=a.reshape(-1,6)
    n=np.stack([(a==k).sum(1) for k in range(3)],1)
    return np.where((n==n.max(1,keepdims=True)).sum(1)>1,1,n.argmax(1))
old=np.array(['低中高'.index(k) for k in t.vote])
base=vote(old)
ref=pd.DataFrame(read('20261222_nine/tables/predictions.csv')).query("mode=='text' and key=='text'")
assert np.array_equal(ids,ref.id) and np.array_equal(L[base],ref.pred) and sum(base==y)==14
assert np.array_equal(np.array([int(d["pred"]) for d in read('20261215_fusion_main_level_2/tables/llm_answers.csv')]),old)
orig={4:grid()[0],2:(1000,2000)}
def show(z):return '/'.join(f'{k/(100 if len(z)==4 else 1000):g}' for k in z)
def score(p,ix):
    cm=np.bincount(y[ix]*3+p[ix],minlength=9).reshape(3,3)
    return dict(正解=int(np.trace(cm)),正解率=np.trace(cm)/len(ix),MacroF1=(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean(),
                **dict(zip(L,cm.diagonal())),**{a+'→'+b:int(cm[i,j]) for i,a in enumerate(L) for j,b in enumerate(L)})
allids=np.arange(32)
def cuts(vals,lo,hi,shift1,shift2,diff,old):
    # Candidate boundaries are represented as closed integer intervals.
    def ranges(shift):
        ticks=np.unique(vals)+shift
        left=np.r_[lo,ticks[(ticks>lo)&(ticks<=hi)]]
        return list(zip(left,np.r_[left[1:]-1,hi]))
    out=[]
    for l,r in ranges(shift1):
        for m,n in ranges(shift2):
            if l+diff>n:continue
            a=min(max(l,old[0]),r,n-diff)
            b=max(min(max(m,old[1]),n),a+diff)
            assert l<=a<=r and m<=b<=n and a+diff<=b
            out.append((a,b))
    return np.array(out)
def candidates(ix,k):
    m=np.isin(np.arange(192)//6,ix)
    if k==2:return cuts(w[m],0,3000,1,1,1,orig[2])
    sc=cuts(s[m],100,300,0,0,0,(150,240))
    vc=cuts(v[m],0,300,0,1,1,(100,200))
    return np.hstack((np.repeat(sc,len(vc),axis=0),np.tile(vc,(len(sc),1))))[:,[0,2,1,3]]
def votes(z):
    if z.shape[1]==2:return np.stack([vote(answers(c)) for c in z])
    a,b,c,d=z.T
    def counts(first,second,high):
        pair=np.stack([first,second],1)
        vals,idx=np.unique(pair,axis=0,return_inverse=True)
        i,j=vals.T
        ok=(s>i[:,None])|(v>=j[:,None]) if high else (s<=i[:,None])&(v<=j[:,None])
        return ok.reshape(-1,32,6).sum(2,dtype=np.int8)[idx.ravel()]
    low=counts(a,b,False);high=counts(c,d,True);mid=6-low-high
    return np.where((low>mid)&(low>high),0,np.where((high>mid)&(high>low),2,1)).astype(np.int8)
def select(z,p,ix):
    a=p[:,ix];b=y[ix]
    correct=(a==b).sum(1)
    win=np.where(correct==correct.max())[0]
    h=a[win]
    f=np.mean([2*((h==k)&(b==k)).sum(1)/((h==k).sum(1)+(b==k).sum()) for k in range(3)],axis=0)
    j=min(range(len(win)),key=lambda r:(-round(float(f[r]),12),abs(z[win[r]]-orig[z.shape[1]]).sum(),*z[win[r]]))
    return win[j],win,correct
def main():
    frozen=pd.DataFrame(read('20261214_main_level_2/tables/answer_predictions.csv'))
    for k,tag in [(4,"threshold"),(2,"60_40")]:
        f=frozen[(frozen.cohort_size=="32")&(frozen.model=="original_features_"+tag)]
        assert np.array_equal(answers(orig[k]),f.pred.to_numpy(int))
    print('replay OK',score(base,allids),flush=True)
    folds=[];more=[]
    for k in [4,2]:
        loo=[]
        for i in [-1,*allids]:
            ix=allids[allids!=i]
            z=candidates(ix,k)
            p=votes(z)
            j,wins,nums=select(z,p,ix)
            cfg=z[j];pred=p[j]
            assert np.array_equal(vote(answers(cfg)),pred)
            folds.append(dict(方式=k,評価='全員' if i<0 else ids[i],候補数=len(z),最高同数=len(wins),閾値=show(cfg),設定=json.dumps(cfg.tolist()),選択側正解=int(nums[j]),本人予測='' if i<0 else L[pred[i]]))
            if i<0:
                save(f'{k}閾値_同率最高',[dict(閾値=show(z[r]),**score(p[r],ix)) for r in wins])
                save(f'{k}閾値_正解分布',[dict(正解人数=c,条件数=n) for c,n in enumerate(np.bincount(nums))])
                print(k,folds[-1],score(pred,ix),score(vote(answers(orig[k])),ix),flush=True)
            else:loo.append(pred[i])
            if k==4:
                more.extend([*cfg.tolist(),int(s[r]),int(v[r])] for r in range(192) if i<0 or r//6==i)
        print('LOPO',k,score(np.array(loo),allids),flush=True)
    save('選択記録',folds)
    with (H/'additional.json').open('x') as f:json.dump(more,f)
if __name__=='__main__':main()
