"""Check whether the new flux result depends on one frozen VAD or on baseline voice."""
import importlib.util
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import search_score_features_classifiers as s
from search_score_features_classifiers import np,pd,write,sha,EDGES
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

OUT=s.HERE/'scoring_spectral_flux_sensitivity'
OLD=s.AUDIO/'extract.py'
RAW=s.ROOT/'20261028/extended_vad_search/source_hashes_private.csv'
X=None
SETTINGS=('frozen','legacy','gap035','unmerged')


def init():
    global X
    y=importlib.util.spec_from_file_location('readonly_flux_extraction',OLD);X=importlib.util.module_from_spec(y)
    y.loader.exec_module(X)
    os.environ['NUMBA_CACHE_DIR']=str(OUT/'cache')
    X.initialize()


def extract(r):
    librosa=X.G['librosa']
    p=Path(r['path']);h=sha(p);assert h==r['sha256']
    audio,sr=librosa.load(p,sr=16000,mono=True)
    rms=librosa.feature.rms(y=audio,frame_length=512,hop_length=160,center=True)[0]
    db=20*np.log10(rms+1e-10)
    S=np.abs(librosa.stft(audio,n_fft=512,hop_length=160,center=True))
    norm=S/(np.linalg.norm(S,axis=0,keepdims=True)+1e-12)
    flux=np.linalg.norm(np.diff(norm,axis=1),axis=0)
    a=X.G['a']
    def f(mask):
        assert len(mask)==len(db)
        v=mask[1:]&mask[:-1]
        return float(flux[v].mean()) if v.any() else np.nan
    primary,original,*_=X.segment(db,a.WIN)
    values={'frozen':f(primary),'unmerged':f(original),
            'legacy':f(X.segment(db,a.BASE)[0]),'gap035':f(X.segment(db,dict(a.WIN,gap_seconds=.35))[0])}
    assert sha(p)==h
    return dict(recording=int(r['recording']),**values)


def study(d,features):
    ds=d.d;maps=ds.map
    traw=features.loc[maps.answer,list(SETTINGS)].to_numpy()
    braw=features.loc[maps.baseline,list(SETTINGS)].to_numpy()
    sums=pd.DataFrame({'participant_id':ds.x.participant_id,'answer_flux':traw[:,0],'baseline_flux':braw[:,0]})
    agg=sums.groupby('participant_id').mean().loc[ds.ids]
    rr=[]
    for how,score in d.calibrate(list(range(28))).items():
        for cohort,ix in [('all28',np.arange(28)),('old20',ds.old),('new8',ds.new)]:
            for col in agg:
                rr.append(dict(method=how,scope=cohort,feature=col,rho=s.rankcorr(agg[col].to_numpy()[ix],score[ix],5)))
    tasks=[('LOPO',[j for j in range(28) if j!=i],[i]) for i in range(28)]
    tasks += [('旧20→追加8',list(ds.old),list(ds.new))]
    out=[]
    for scope,train,test in tasks:
        mat,_,_,scores=d.prepared(train)
        d.fold_sources.clear()
        tr=ds.rows(train); te=np.concatenate([ds.person_rows[i] for i in test]);owner=ds.who[tr]
        blocks={('none','none'):mat[:,:5]}
        for j,variant in enumerate(SETTINGS):
            delta=traw[:,j]-braw[:,j]
            v=dict(raw=traw[:,j], baseline=braw[:,j], difference=delta,
                   relative=delta/(abs(braw[:,j])+max(.1*np.nanmedian(abs(braw[tr,j])),.001)),
                   separate=np.c_[traw[:,j],braw[:,j]])
            for style,u in v.items():
                z=np.asarray(u).reshape(len(mat),-1).copy()
                if style!='baseline':
                    for q in range(6):
                        z[ds.slots==q]-=np.nanmedian(z[tr[ds.slots[tr]==q]],axis=0)
                imp=SimpleImputer(strategy='median',keep_empty_features=True).fit(z[tr])
                zz=imp.transform(z);z=RobustScaler().fit(zz[tr]).transform(zz)
                blocks[variant,style]=np.c_[mat[:,:5],z]
        for how,score in scores.items():
            y=np.searchsorted(EDGES,np.round(score,10),side='right')
            cc=np.bincount(y[owner],minlength=3);p=np.flatnonzero(cc);w=len(tr)/(len(p)*cc[y[owner]])
            for (seg,style),z in blocks.items():
                pp=s.classify('LR',.1,z[tr],z[te],y[owner],score[owner],w,p,cc)[0]
                for i,q in zip(test,pp.argmax(1)):
                    out.append(dict(scope=scope,method=how,setting=seg,feature_input=style,id=ds.ids[i],truth=y[i],pred=q))
    f=pd.DataFrame(out); sm=s.summarize(f,['scope','method','setting','feature_input'])
    return rr,f,sm


def main():
    if OUT.exists():raise FileExistsError(OUT)
    start=time.monotonic()
    OUT.mkdir()
    raw=pd.read_csv(RAW).sort_values('recording')
    assert len(raw)==196 and raw.recording.is_unique
    with ProcessPoolExecutor(max_workers=4,initializer=init,mp_context=get_context('spawn')) as p:
        vals=pd.DataFrame(list(p.map(extract,raw.to_dict('records'),chunksize=4))).set_index('recording')
    check=pd.read_csv(s.AUDIO/'recording_features_196.csv').set_index('recording').loc[vals.index,'flux']
    err=np.max(abs(check.to_numpy()-vals['frozen'].to_numpy()))
    assert err<1e-10,err
    d=s.Study((('LR',.1),),['uniform','linear'])
    r,f,sm=study(d,vals)
    write(OUT,'検出条件別のスペクトル変化量.csv',vals.reset_index())
    write(OUT,'回答音声・基準音声の得点相関.csv',r)
    write(OUT,'検出と補正を変えた結果.csv',sm)
    write(OUT,'検出と補正を変えた個人別予測.csv',f)
    (OUT/'検証.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,n_recordings=196,
        reproduced_original_max_difference=err,score_types=['uniform','linear'],
        frozen_legacy_feature_columns_baseline_and_classifier=True,
        limitation='Audio and baseline from same participant; alternate extraction is sensitivity on same 28, not causal or deployment validation.'),
        ensure_ascii=False,indent=2))
    print('spectral flux sensitivity finished',round(time.monotonic()-start,1))


if __name__=='__main__':main()
