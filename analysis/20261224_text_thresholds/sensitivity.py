from summarize import *
def changes():
    out=[]
    for k in [4,2]:
        for j in range(k):
            for r in range(100 if k==4 and j%2==0 else 0,301 if k==4 else 3001):
                z=list(orig[k]);z[j]=r
                if (k==4 and (z[0]>z[2] or z[1]>=z[3])) or (k==2 and z[0]>=z[1]):continue
                a=answers(z)
                out.append(dict(数式=k,どこ=['文章低上限','語彙低上限','文章高境界','語彙高下限','平均中下限','平均高下限'][j+(4 if k==2 else 0)],
                                閾値=r/(100 if k==4 else 1000),回答低=sum(a==0),回答中=sum(a==1),回答高=sum(a==2),**score(vote(a),allids)))
    save('単一箇所の変更',out)
    b=pd.DataFrame(out)
    for g,h in b.groupby('どこ'):
        win=h[h.正解==h.正解.max()]
        print(g,win.正解.iloc[0],win.閾値.min(),win.閾値.max(),len(win))
def overlap():
    out=[];slices=[]
    for z in [orig[2],cfg(2,-1)]:
        a=answers(z);p=vote(a)
        for j in range(32):
            ix=slice(6*j,6*j+6)
            out.append(dict(平均点境界=show(z),被験者=ids[j],正解=L[y[j]],判定=L[p[j]],低票=sum(a[ix]==0),中票=sum(a[ix]==1),高票=sum(a[ix]==2),
                       **{f'q{k+1}':pt/1000 for k,pt in enumerate(w[ix])}))
        for j in range(3):
            ix=np.repeat(y==j,6)
            slices.append(dict(平均点境界=show(z),筆記=L[j],人数=sum(y==j),回答数=sum(ix),低票=sum(a[ix]==0),中票=sum(a[ix]==1),高票=sum(a[ix]==2),
                               低判定=sum((y==j)&(p==0)),中判定=sum((y==j)&(p==1)),高判定=sum((y==j)&(p==2))))
    save("得点帯別の回答票",slices)
    save("各人の6回答の加重点",out)
    print(pd.DataFrame(slices).to_string(index=False))
if __name__=="__main__":changes();overlap()
