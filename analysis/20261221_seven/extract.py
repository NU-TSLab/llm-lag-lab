from audio import *
sys.path.insert(0,str(C/'analysis_output'))
from analyze import vad, MAIN
import librosa, soundfile as sf
from concurrent.futures import ProcessPoolExecutor
def one(row):
    i,cond,n,t,p,h=row
    assert sha(p)==h
    y,sr=librosa.load(p,sr=16000,mono=True)
    db=20*np.log10(librosa.feature.rms(y=y,frame_length=512,hop_length=160,center=True)[0]+1e-10)
    with (H/'cache'/(h+'.npy')).open('xb') as f:np.save(f,db)
    m=vad(db,MAIN,len(y)/sr)
    return dict(id=i,condition=cond,q=n,selected=t,sha=h,**m)
if __name__=='__main__':
    rows=list(paths())
    one0=one(rows[0])
    with ProcessPoolExecutor(3) as pool:
        df=pd.DataFrame([one0]+list(pool.map(one,rows[1:])))
    df['q']=df.q.astype(str)
    a=df.query('condition!="main"').copy()
    b=df.query('condition=="main"').set_index(['id','q'])
    ref=pd.read_csv(C/'analysis_output/results/特徴_回答別.csv',dtype={'slot':str}).rename(columns={'slot':'q'})
    x=a.merge(ref,on=['id','condition','q'],validate='one_to_one')
    assert len(x)==196 and a.selected.sum()==140
    for k in ['onset','run_mean','ratio','pause_mean','runs']:np.testing.assert_allclose(x[k+'_x'],x[k+'_y'],atol=1e-10,rtol=0)
    m=pd.read_csv(R/'analysis/20261210_lopo32/results/features_192_answers.csv')
    for v in ['', 'normal_']:
        ix=[(k,'normal' if v else q) for k,q in zip(m.participant_id,m.question_id)]
        for k in ['onset','run_mean','ratio']:np.testing.assert_allclose(b.loc[ix,k],m[v+k],rtol=0,atol=1e-10)
    df.to_csv(H/'tables/vad.csv',mode='x',index=False)
    print(df.groupby('condition').duration.agg(['size','sum','median','max']))
    print(df.groupby('condition').runs.min())
