from search import *
from scipy.stats import binomtest
from collections import Counter
import sys
configs=pd.read_csv(H/"選択記録.csv")
summary=[];people=[];calls={};dups=[]
def cfg(k,i):
    r=configs[(configs.方式==k)&(configs.評価==("全員" if i<0 else ids[i]))]
    return tuple(json.loads(r.設定.iloc[0]))
def get_calls():
    for fn in ["calls.jsonl","weighted_calls.jsonl"]:
        path=H/fn
        if not path.exists():continue
        for r in map(json.loads,path.read_text().splitlines()):
            if "pred" not in r:continue
            key=tuple(r["job"])
            if key in calls:
                dups.append((key,calls[key],r["pred"]))
                continue
            calls[key]=r["pred"]
def lab(z,person=-1):
    return np.array([calls.get((*z,s[j],v[j]),-1) for j in range(192) if person<0 or j//6==person])
def result(label,aa,setting):
    assert aa.shape==(192,) and np.all((0<=aa)&(aa<=2))
    p=vote(aa)
    improve=(p==y)&(base!=y)
    lost=(p!=y)&(base==y)
    summary.append(dict(方式=label,閾値=setting if isinstance(setting,str) else '各回で選択',**score(p,allids),
                旧LLM誤から正=improve.sum(),旧LLM正から誤=lost.sum(),低票=(aa==0).sum(),中票=(aa==1).sum(),高票=(aa==2).sum()))
    for j in allids:
        people.append(dict(方式=label,被験者=ids[j],筆記=int(pts[j]),正解=L[y[j]],予測=L[p[j]],閾値=setting if isinstance(setting,str) else setting[j],
          各回答=''.join(L[aa[6*j:6*j+6]]),従来比='改善' if improve[j] else '悪化' if lost[j] else '正解維持' if p[j]==y[j] else '誤り維持'))
    return p
def deterministic():
    result('従来LLM',old,show(orig[4]))
    for k in [4,2]:
        name='個別' if k==4 else '平均'
        result(name+'式・元',answers(orig[k]),show(orig[k]))
        result(name+'式・全体選択',answers(cfg(k,-1)),show(cfg(k,-1)))
        aa=np.concatenate([answers(cfg(k,i))[6*i:6*i+6] for i in allids])
        result(name+'式・LOPO',aa,[show(cfg(k,i)) for i in allids])
def tested():
    get_calls()
    G=np.array(grid());arr=np.stack([lab(z) for z in G])
    for i,z in enumerate(G):
        if (arr[i]<0).any():continue
        result(f'LLM条件{i+1}',arr[i],show(z))
    import itertools
    missing=sorted(set((r,s[i],v[i]) for r,i in zip(*np.where(arr<0))))
    assert len(missing)<=2
    selections=set();bounds=[]
    for values in itertools.product(range(3),repeat=len(missing)):
        trial=arr.copy()
        for (r,a,b),value in zip(missing,values):
            trial[r,(s==a)&(v==b)]=value
        p=np.stack([vote(a) for a in trial])
        j=select(G,p,allids)[0]
        ix=tuple(select(G,p,allids[allids!=i])[0] for i in allids)
        selections.add((j,ix))
        for r in sorted(set(t[0] for t in missing)):
            bounds.append(dict(仮定のみ='・'.join(L[list(values)]),条件=r+1,閾値=show(G[r]),**score(p[r],allids),選択条件=j+1,LOPO正解=sum(p[ix[i],i]==y[i] for i in allids)))
    assert len(selections)==1
    if bounds and '--save' in sys.argv:save("未取得2入力の感度点検",bounds)
    result('LLM9・全体選択',arr[j],show(G[j]))
    aa=np.concatenate([arr[r,i*6:i*6+6] for i,r in enumerate(ix)])
    result('LLM9・LOPO',aa,[show(G[r]) for r in ix])
    print("LLM grid",j+1,Counter(np.array(ix)+1))
    for k in [4,2]:
        name='個別' if k==4 else '平均'
        z=cfg(k,-1)
        a=lab(z)
        if min(a)>=0:result('LLM・'+name+'式の全体閾値',a,show(z))
        aa=np.concatenate([lab(cfg(k,i),i) for i in allids])
        if min(aa)>=0:result('LLM・'+name+'式のLOPO閾値',aa,[show(cfg(k,i)) for i in allids])
    print('extra replies',dups)
def paired():
    b=pd.DataFrame(people)
    out=[]
    rng=np.random.default_rng(20261224)
    ix=rng.integers(32,size=(10000,32))
    for before,after in [
        ('従来LLM','個別式・LOPO'),('従来LLM','平均式・LOPO'),('従来LLM','LLM9・LOPO'),
        ('個別式・元','個別式・LOPO'),('平均式・元','平均式・LOPO'),('LLM条件1','LLM9・LOPO'),
        ('LLM条件1','LLM・個別式のLOPO閾値'),('LLM条件1','LLM・平均式のLOPO閾値')]:
        def ok(key):
            z=b[b.方式==key]
            return (z.正解==z.予測).to_numpy(int)
        if len(ok(after))!=32:continue
        d=ok(after)-ok(before)
        n=(d!=0).sum();pos=(d==1).sum()
        ci=np.quantile(d[ix].mean(1),[.025,.975])
        out.append(dict(比較元=before,比較先=after,改善=pos,悪化=n-pos,正解率差=d.mean(),下限=ci[0],上限=ci[1],
                         正確McNemar未補正=binomtest(pos,n).pvalue if n else 1))
    return out
if __name__=="__main__":
    deterministic()
    tested()
    print(pd.DataFrame(summary)[["方式","閾値","正解","低","中","高","MacroF1","高票"]].to_string(index=False))
    if '--save' in sys.argv:
        assert len(summary)==22-sum((lab(z)<0).any() for z in grid())
        save('方式別精度と混同行列',summary)
        save('被験者別の判定',people)
        save('対応比較',paired())

