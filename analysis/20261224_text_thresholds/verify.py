"""Independent grid verification: eliminate duplicate *boolean masks* rather than cut intervals."""
from search import *
from collections import Counter
def unique_masks(m):
    return np.unique(m,axis=0)
sl=unique_masks(s<=np.arange(100,301)[:,None])
vl=unique_masks(v<=np.arange(0,300)[:,None])
vh=unique_masks(v>=np.arange(1,301)[:,None])
wh=unique_masks(w>=np.arange(0,3001)[:,None])
def count_masks(masks):
    return masks.reshape(len(masks),32,6).sum(2)
def batch(lo,hi):
    middle=6-lo-hi
    return ((lo>np.maximum(hi,middle))*0+1-(lo>np.maximum(hi,middle))+(hi>np.maximum(lo,middle)))
def tally(lo,hi,ok):
    low=count_masks(lo)
    high=count_masks(hi)
    out=Counter()
    for i,j in zip(*np.where(ok)):
        p=batch(low[i],high[j]);out[int((p==y).sum())]+=1
    return out
# S thresholds are nested upper sets. V and W low/high must not overlap.
res=Counter()
for a in sl:
    for c in sl:
        if (a&~c).any():continue
        res.update(tally(a&vl,~c|vh,(vl.astype(int)@vh.T)==0))
r2=tally(~wh,wh,((~wh).astype(int)@wh.T)==0)
for k,r in [(4,res),(2,r2)]:
    hist=pd.read_csv(H/f"{k}閾値_正解分布.csv")
    assert Counter(dict(zip(hist.正解人数,hist.条件数)))==r
    print(k,sum(r.values()),max(r),r[max(r)])
for r in read(H.name+"/選択記録.csv"):
    z=json.loads(r["設定"])
    ans=answers(z).reshape(32,6)
    preds=[]
    for row in ans:
        c=Counter(row)
        preds.append(next(iter(k for k in c if c[k]==max(c.values()))) if list(c.values()).count(max(c.values()))==1 else 1)
    ix=ids!=r["評価"]
    assert sum((np.array(preds)==y)&ix)==int(r["選択側正解"])
    if not ix.all():assert r["本人予測"]==L[np.array(preds)[~ix][0]]
print("66 selected results checked")

