from data import *
def save(name,df):
    pd.DataFrame(df).to_csv(H/(name+'.csv'),encoding='utf-8-sig',index=False,mode='x')
def metrics(p,mask=slice(None)):
    cm=np.bincount((3*y+p)[mask],minlength=9).reshape(3,3)
    f1=(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
    return dict(正解人数=cm.trace(),正解率=cm.trace()/cm.sum(),MacroF1=f1,**{a+'正解':cm[i,i] for i,a in enumerate(lab)},**{a+'予測':cm[:,i].sum() for i,a in enumerate(lab)})
def exact():
    b=sorted({F(0),F(1)}|{F(int(t-j),int(i-j)) for i,j in zip(s,v) for t in [100,200] if i!=j and min(i,j)<=t<=max(i,j)})
    rows=[]
    for l,r in zip(b,b[1:]+[None]):
        for z,ispoint in [(l,True)]+([((l+r)/2,False)] if r is not None else []):
            pred=vote(arithmetic(z),32)[0]
            rows.append(dict(区間=f'[{l}]' if ispoint else f'({l},{r})',左=str(l),右=str(l if ispoint else r),端を含む=ispoint,確認値=str(z),**metrics(pred)))
    save('数式_境界と全区間',rows)
    top=max(a['正解人数'] for a in rows)
    spans=[]
    for i,a in enumerate(rows):
        if a['正解人数']==top:
            if i==0 or rows[i-1]['正解人数']!=top:spans.append([a,a])
            else:spans[-1][-1]=a
    desc='、'.join(('[' if l['端を含む'] else '(')+l['左']+', '+r['右']+(']' if r['端を含む'] else ')') for l,r in spans)
    print('exact',top,len(b),desc)
    return top,desc
def select(pred,mask=slice(None)):
    def score(w):
        m=metrics(pred[w],mask)
        return m['正解人数'],round(m['MacroF1'],12),-abs(w-60),-w
    return max(pred,key=score)
def incoming():
    done={}
    for a in map(json.loads,(H/'calls.jsonl').read_text().splitlines()):
        if 'pred' in a:
            k=tuple(a['job'])
            assert k not in done
            done[k]=a
    print('Received',len(done),'fallback',sum(not a['parsed'] for a in done.values()))
    grid={}
    for w in range(11):
        if all((w,i,j) in done for i,j in u):
            grid[10*w]=np.array([done[w,i,j]['pred'] for i,j in u])
    return grid
def run(name,grid):
    pred={w:vote(ans,32)[0] for w,ans in grid.items()}
    best=select(pred)
    rows=[dict(文章重み百分率=w,専門語彙重み百分率=100-w,**metrics(p)) for w,p in pred.items()]
    wins=[w for w,p in pred.items() if sum(y==p)==sum(y==pred[best])]
    print(name, 'best',best,wins,metrics(pred[best]))
    print('confusion',confusion_matrix(y,pred[best]))
    save(name+'_全比率',rows)
    save(name+'_全員の判定',[dict(文章重み百分率=w,被験者=ids[j],筆記点=pts[j],正解=lab[y[j]],判定=lab[p[j]],票低=n[0],票中=n[1],票高=n[2],各回答の判定=''.join(lab[grid[w][6*j:6*j+6]])) for w,p in pred.items() for j,n in enumerate(vote(grid[w],32)[1])])
    chosen=[select(pred,np.arange(32)!=j) for j in range(32)]
    cv=np.array([pred[w][j] for j,w in enumerate(chosen)])
    print('LOPO',metrics(cv),np.unique(chosen,return_counts=True))
    save(name+'_LOPO',dict(被験者=ids,筆記点=pts,正解=lab[y],学習側で選択した文章重み百分率=chosen,判定=lab[cv]))
    return best,wins,cv,chosen

