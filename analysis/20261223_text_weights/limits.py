"""Cross-check by direct rational arithmetic at all breakpoints and open intervals."""
from results import *
from collections import Counter
def check():
    records=[]
    for method in ['数式','LLM']:
        if method=='数式':
            vals=pd.read_csv(H/'数式_境界と全区間.csv')
            wlist=list(map(F,vals.確認値))
            m={w:arithmetic(w) for w in wlist}
        else:
            grid=incoming()
            assert len(grid)==11
            m={F(w,100):a for w,a in grid.items()}
        preds=[]
        for k,(w,a) in enumerate(m.items()):
            if method=='数式':
                numeric=[F(str(i))*w+F(str(j))*(1-w) for i,j in u]
                assert [(g>=1)+(g>=2) for g in numeric]==a.tolist()
            pred=[]
            for r in a.reshape(32,6):
                z=Counter(r).most_common()
                pred.append(1 if len(z)>1 and z[0][1]==z[1][1] else z[0][0])
            assert pred==vote(a,32)[0].tolist()
            if method=='数式':assert sum(pred==y)==vals.正解人数[k]
            preds.append(pred)
        for j in range(32):
            observed=sorted(set(np.array(preds)[:,j]))
            arr=np.stack(list(m.values()))[:,6*j:6*j+6]
            records.append(dict(方式=method,被験者=ids[j],筆記点=pts[j],正解=lab[y[j]],出た判定='・'.join(lab[observed]),どの比率でも誤り='はい' if y[j] not in observed else 'いいえ',正解クラスの最大票数=int((arr==y[j]).sum(1).max()),高の最大票数=int((arr==2).sum(1).max())))
    save('比率を変えても誤る人',records)
if __name__=='__main__':check()
