from models import *
def qc(df):
    flags=pd.DataFrame(dict(short=df.speech_span_seconds<3,no_words=df.mora<1,
                 time_shift=df.outside>.1*df.mora,fast=df.art>20,uncertain=df.confidence<.6))
    mask=flags.any(axis=1)
    out=pd.concat([df[['id','q','condition','selected','speech_span_seconds','mora','confidence','outside','S','W']],flags],axis=1)
    if not (D/'review.csv').exists():save('review',out[mask])
    print(out[mask].groupby(['condition','selected']).size())
    print(flags.sum())
    a=df.copy()
    a.loc[mask,['S','W']]=np.nan
    return a
def alternative():
    d=get('seven')
    masked=qc(d)
    sys.path.insert(0,str(H));from pilot import pilot
    pilot(masked,'SW','filtered')
    for col,key,slug in [('W','w2','two'),('W','w4','four'),('S','art','articulation'),(None,None,'filtered')]:
        a=d.copy()
        if col:a[col]=d[key]
        else:a=masked
        run(a,K,slug,workers=8)
    dg=d.copy()
    pilot(dg,['art','w2','w4'],'extra_rate')
if __name__=='__main__':alternative()
