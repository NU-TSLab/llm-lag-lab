"""Build the restricted, blinded audio kit and software-test inputs; do not rate."""
import shutil
import soundfile as sf
from person import OUT, ROOT, IDS, SEED, np, pd, require, dump
from run_audio import files

def main():
    require()
    kit=OUT/'kit'; dest=kit/'audio'; dest.mkdir(mode=0o700,exist_ok=False)
    all_paths,_=files()
    ix=[(p,f'q{j}') for p in IDS[:28] for j in range(1,7)]
    order=np.random.default_rng(SEED+601).permutation(len(ix))
    public=[];private=[];data=[]
    for ii,pos in enumerate(order,1):
        p,q=ix[pos]
        code=f'OR{ii:03}'
        src=all_paths[p,q];target=dest/f'{code}.wav'
        # Write just the decoded samples and standard audio header to remove arbitrary metadata.
        info=sf.info(src)
        dtype={'PCM_U8':'int16','PCM_S8':'int16','PCM_16':'int16','PCM_24':'int32',
               'PCM_32':'int32','FLOAT':'float32','DOUBLE':'float64'}[info.subtype]
        z,rate=sf.read(src,dtype=dtype,always_2d=True)
        with target.open('xb') as f:
            sf.write(f,z,rate,format='WAV',subtype=info.subtype)
        z2,rt=sf.read(target,dtype=dtype,always_2d=True)
        assert rt==rate and np.array_equal(z,z2) and len(z)>0
        public.append(dict(clip_id=code,question_id=q,audio=f'audio/{code}.wav',score='',note=''))
        private.append(dict(clip_id=code,question_id=q,participant_id=p))
        data.append(dict(clip_id=code,sampling_rate=rate,frames=len(z),channels=z.shape[1],subtype=info.subtype,sample_exact=True))
    for m in ('A','B'):
        pd.DataFrame(public).to_csv(kit/f'rater_{m}.csv',mode='x',index=False,encoding='utf-8-sig')
    pd.DataFrame(private).to_csv(OUT/'private/score_key.csv',mode='x',index=False,encoding='utf-8-sig')
    pd.DataFrame(data).to_csv(OUT/'private/audio_copy_validation.csv',mode='x',index=False)
    with (kit/'questions.txt').open('xb') as f,(ROOT/'問題文.txt').open('rb') as src:
        shutil.copyfileobj(src,f)
    rg=np.random.default_rng(SEED+602)
    dummy=rg.integers(0,4,len(ix))
    alt=np.clip(dummy+rg.choice([-1,0,1],size=len(ix)),0,3)
    for label,vals in zip('AB',[dummy,alt]):
        pd.DataFrame(public).assign(score=vals,note='SYNTHETIC SOFTWARE TEST ONLY').to_csv(
            OUT/f'test_dummy/DUMMY_RATER_{label}.csv',mode='x',index=False,encoding='utf-8-sig')
    dump('kit_validation.json',dict(people=28,clips=168,audio_bit_exact_decoded=True,rated_by_assistant=False,
         randomized_order_seed=SEED+601,dummy_seed=SEED+602,private_key='private/score_key.csv'))

if __name__=='__main__':
    main()
