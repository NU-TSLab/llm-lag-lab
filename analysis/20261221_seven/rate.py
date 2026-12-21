"""Use sentence-level readings; allocate token mora to aligned ASR word spans."""
from base import *
from sudachipy import dictionary
tok=dictionary.Dictionary().create()
def count(read):
    return sum('ァ'<=a<='ヶ' or a=='ー' for a in read if a not in 'ァィゥェォャュョヮ')
def tokens(words):
    text=''.join(w[0] for w in words)
    bychar=np.zeros(len(text))
    unknown=0
    for token in tok.tokenize(text):
        reading=token.reading_form()
        n=count(reading)
        if n==0 and re.search(r'\w',token.surface()):unknown+=1
        beg,end=token.begin(),token.end()
        if end>beg:bychar[beg:end]+=n/(end-beg)
    ends=np.cumsum([len(w[0]) for w in words])
    weights=np.diff(np.r_[0,bychar.cumsum()[ends-1]]) if len(ends) else np.array([])
    return weights,unknown
def local(w,start,end,beg,d,step):
    n=max(2,int(d/step+.5))
    x=np.linspace(beg,beg+d,n+1)
    left=np.clip(start,beg,beg+d)
    right=np.maximum(left,np.clip(end,beg,beg+d))
    mask=right>left
    length=np.maximum(0,np.minimum(x[1:,None],right[mask])-np.maximum(x[:-1,None],left[mask]))
    counts=(length/(right[mask]-left[mask]))@w[mask]
    np.add.at(counts,np.clip(np.searchsorted(x,left[~mask],side='right')-1,0,n-1),w[~mask])
    assert np.isclose(counts.sum(),w.sum())
    return np.std(counts*n/d)
def speed(sha,phase=None):
    words=json.loads((H/'cache/asr'/(sha+'.json')).read_text())
    w,unknown=tokens(words)
    start=np.array([v[1] for v in words]);end=np.array([v[2] for v in words])
    m=w.sum()
    if phase is None:return w,start,end
    t,d,a=phase
    status=dict(mora=round(m),unknown=unknown,words=len(words),confidence=np.mean([v[3] for v in words]) if words else np.nan,
        outside=float(w[(end<t)|(start>t+d)].sum()),zero_length=int(sum(end==start)))
    if m<1:return status
    return dict(**status,S=m/d,art=m/a,W=local(w,start,end,t,d,3),w2=local(w,start,end,t,d,2),w4=local(w,start,end,t,d,4))
def collect(part=False):
    d=raw(get('vad'))
    valid=d.sha.apply(lambda h:(H/'cache/asr'/(h+'.json')).exists())
    if not part:assert valid.all()
    d=d[valid].reset_index(drop=True)
    z=pd.DataFrame([speed(r.sha,(r.onset,r.speech_span_seconds,r.active_seconds)) for r in d.itertuples()])
    frame=pd.concat([d,z],axis=1)
    print(z.describe().round(3).T.to_string())
    print(frame.groupby('condition').mora.agg(['size','min','max']))
    print('zero mora',len(z[z.mora==0]))
    if not part:save('seven',frame)
if __name__=='__main__':collect('part' in sys.argv)
