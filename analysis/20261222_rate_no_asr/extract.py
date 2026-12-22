from shared import *
import parselmouth as pm
import soundfile as sf
from scipy.signal import butter,sosfiltfilt,find_peaks,resample_poly
from scipy.ndimage import gaussian_filter1d
from math import gcd
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter as clock
from multiprocessing import get_context
FS=16000
BP=butter(3,[300,3500],fs=FS,btype="bandpass",output="sos")
# F1,F2 heuristic anchors in Hz for a,i,u,e,o
anchors=np.array([[780,1300],[310,2400],[370,1400],[520,1920],[530,920]])
def peaks(x,prom,height):
    return find_peaks(x,distance=8,prominence=prom,height=height)[0]
def one(item):
    path,r=item
    st=clock()
    assert m.sha(path)==r.sha
    x,sr=sf.read(path,always_2d=True)
    x=x.mean(axis=1)
    if sr!=FS:x=resample_poly(x,FS//gcd(sr,FS),sr//gcd(sr,FS))
    assert abs(len(x)/FS-r.duration)<.002
    snd=pm.Sound(x,sampling_frequency=FS)
    D=r.speech_span_seconds
    grid=np.arange(0,len(x)/FS,.01)
    part=(grid>=r.onset-1e-7)&(grid<r.onset+D-1e-7)
    out=dict(id=r.id,condition=r.condition,q=r.q,selected=r.selected,duration=r.duration,span=D,io=clock()-st)
    def pack(k,ix):
        time=grid[ix[part[ix]]]-r.onset
        num=len(time)
        out[k+'_count']=num
        out[k]=num/D if num else np.nan
        bins=max(2,int(D/3+.5))
        out[k.lower()]=np.std(np.histogram(time.clip(0,D),bins,(0,D))[0]*bins/D) if num else np.nan
    st=clock()
    pitch=snd.to_pitch(time_step=.01,pitch_floor=75,pitch_ceiling=500)
    voiced=np.interp(grid,pitch.xs(),pitch.selected_array['frequency'],left=0,right=0)>=75
    level=snd.to_intensity(minimum_pitch=75,time_step=.01)
    db=np.interp(grid,level.xs(),level.values[0])
    ref=np.percentile(db[part],99)
    out['shared']=clock()-st
    st=clock()
    ix=peaks(db,2,ref-25)
    pack('N',ix[voiced[ix]])
    out['tN']=clock()-st
    st=clock()
    fm=snd.to_formant_burg(time_step=.01,maximum_formant=5250,max_number_of_formants=5,window_length=.025)
    valid=np.flatnonzero(voiced & (db>=ref-25))
    quality=np.zeros(len(grid))
    if len(valid):
        freq=np.array([[fm.get_value_at_time(k,tt) for k in (1,2)] for tt in grid[valid]])
        dist=np.sum((np.log(freq[:,None,:]/anchors)/[.22,.16])**2,2)
        quality[valid]=np.nan_to_num(np.exp(-.5*dist.min(1)))*np.clip((db[valid]-ref+25)/25,0,1)
    pack('V',peaks(gaussian_filter1d(quality,1.2),.065,.10))
    out['tV']=clock()-st
    st=clock()
    y=np.abs(sosfiltfilt(BP,x))
    env=gaussian_filter1d(np.pad(y,(0,len(grid)*160-len(y))).reshape(-1,160).mean(axis=1),1.5)
    edb=20*np.log10(env+1e-10)
    pack('E',peaks(edb,3,np.percentile(edb[part],99)-25))
    out['tE']=clock()-st
    return out

if __name__=='__main__':
    from types import SimpleNamespace
    assert len(get('gate'))==15
    paths={(i,t,q):(path,h) for i,t,q,sel,path,h in m.paths()}
    data=[]
    for row in m.get('vad').to_dict('records'):
        path,h=paths[row['id'],row['condition'],row['q']]
        assert row['sha']==h
        data.append((path,SimpleNamespace(**row)))
    assert len(data)==420
    results=[]
    t=clock()
    with ProcessPoolExecutor(8,mp_context=get_context('fork')) as ex:
        for i,d in enumerate(ex.map(one,data)):
            results.append(d)
            if (i+1)%70==0:print(i+1,clock()-t,flush=True)
    save('detected',results)
    save('time',[dict(sec=clock()-t,workers=8,praat=pm.PRAAT_VERSION,parselmouth=pm.__version__)])

