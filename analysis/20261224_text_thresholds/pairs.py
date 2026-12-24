from search import *
from itertools import combinations
both={}
for k in (4,2):
    p=votes(candidates(allids,k))
    z=(p==y).astype(int)
    both[k]=z.T@z
    assert z.sum(axis=0).min()>0
out=[]
for i,j in combinations(allids,2):
    if y[i]==y[j]:continue
    if y[i]>y[j]:i,j=j,i
    out.append(dict(ID1=ids[i],点数1=pts[i],クラス1=L[y[i]],加重点1=' / '.join(f'{r/1000:.3f}' for r in sorted(w.reshape(-1,6)[i])),
                    ID2=ids[j],点数2=pts[j],クラス2=L[y[j]],加重点2=' / '.join(f'{r/1000:.3f}' for r in sorted(w.reshape(-1,6)[j])),
                    個別式両方正解の条件数=both[4][i,j],平均式両方正解の条件数=both[2][i,j],両方式で同時正解なし=int(both[4][i,j]==both[2][i,j]==0)))
save('得点帯の異なる2人の同時正解',out)
r=pd.DataFrame(out)
print(len(r),r.groupby(['クラス1','クラス2']).両方式で同時正解なし.agg(['sum','count']))
print(r[r.両方式で同時正解なし==1].sort_values('点数1').head(3))
print((r.個別式両方正解の条件数==0).sum(),(r.平均式両方正解の条件数==0).sum())

