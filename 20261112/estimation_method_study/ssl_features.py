"""Frozen WavLM-base-plus, all196 recordings, no VAD re-optimization or remote use."""
from research import *
import socket
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import torch, librosa
from transformers import WavLMModel, Wav2Vec2FeatureExtractor


def main():
    torch.set_num_threads(2)
    cached=Path('/home/ts-lab/.cache/huggingface/hub/models--microsoft--wavlm-base-plus/snapshots')
    directory=cached/'4c66d4806a428f2e922ccfa1a962776e232d487b'
    if not directory.is_dir():raise RuntimeError('The pinned WavLM revision is not cached locally')
    sources=[p.resolve() for p in directory.iterdir() if p.is_file()]
    csv_new('ssl/readonly_model_sources.csv',[dict(path=str(p),sha256=sha(p)) for p in sources])
    manifest=pd.read_csv(ROOT/'20261028/extended_vad_search/source_hashes_private.csv')
    assert np.array_equal(manifest.recording.to_numpy(),np.arange(196))
    json_new('ssl/protocol.json',dict(model='microsoft/wavlm-base-plus',revision=directory.name,
        layer='last hidden state',sample_rate=16000,channels='mono',segment_seconds=8.,batch_size=4,
        segment_normalization='Feature extractor pretrained default, per segment',
        pool='mean across valid last-layer frames, weighted by valid frame count across segments',
        silence='No VAD/silence cutting',n_recordings=196,fine_tuning=False,
        aim='Test whether richer frozen speech representations add information beyond the old three temporal features.',
        caution='WavLM can encode speaker/content/channel; embedding similarity is not knowledge correctness.'))
    attempts=[]
    def blocked(*a,**k):
        attempts.append('blocked socket');raise RuntimeError('Network disabled for audio feature extraction')
    socket.socket.connect=blocked
    extractor=Wav2Vec2FeatureExtractor.from_pretrained(str(directory),local_files_only=True)
    model=WavLMModel.from_pretrained(str(directory),local_files_only=True).eval().to('cpu')
    vectors=[];metadata=[];start=time.monotonic()
    for i,row in enumerate(manifest.itertuples()):
        assert sha(row.path)==row.sha256
        audio,sr=librosa.load(row.path,sr=16000,mono=True)
        pieces=[audio[p:p+128000] for p in range(0,len(audio),128000)]
        # A last tail shorter than the convolution receptive field is appended, never dropped.
        if len(pieces)>1 and len(pieces[-1])<400:
            pieces[-2]=np.r_[pieces[-2],pieces[-1]];pieces.pop()
        weighted=np.zeros(model.config.hidden_size,float);total=0
        with torch.inference_mode():
            for p in range(0,len(pieces),4):
                batch=extractor(pieces[p:p+4],sampling_rate=sr,return_tensors='pt',padding=True,return_attention_mask=True)
                hidden=model(**batch).last_hidden_state
                mask=model._get_feature_vector_attention_mask(hidden.shape[1],batch.attention_mask).bool()
                weighted+=hidden[mask].sum(0).double().numpy();total+=int(mask.sum())
        assert total>0
        vector=weighted/total;assert np.isfinite(vector).all()
        vectors.append(vector)
        metadata.append(dict(recording=int(row.recording),path=row.path,sha256=row.sha256,
            duration=len(audio)/sr,valid_frames=total,segments=len(pieces)))
        with new_path(f'ssl/records/recording_{i:03d}.npz').open('xb') as f:
            np.savez_compressed(f,embedding=vector,recording=int(row.recording),frames=total)
        if (i+1)%14==0:print('WavLM extraction',i+1,'/196','seconds',round(time.monotonic()-start,1),flush=True)
    with new_path('ssl/recording_embeddings.npz').open('xb') as f:
        np.savez_compressed(f,embeddings=np.asarray(vectors))
    csv_new('ssl/recording_manifest.csv',metadata)
    json_new('ssl/validation.json',dict(seconds=time.monotonic()-start,network_attempts=attempts,
        all196_recordings=True,feature_dimensions=len(vectors[0]),original_audio_unchanged=True,
        pretrained_model_unchanged=all(sha(p)==r.sha256 for p,r in zip(sources,pd.read_csv(OUT/'ssl/readonly_model_sources.csv').itertuples()))))
    print('WavLM completed',len(vectors),'recordings',flush=True)


if __name__=='__main__':main()
