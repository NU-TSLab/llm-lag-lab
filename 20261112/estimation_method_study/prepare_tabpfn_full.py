from research import *
from huggingface_hub import hf_hub_download
import shutil


def main():
    info=next(r for r in json.loads((OUT/'foundation/public_metadata.json').read_text()) if r['repo']=='Prior-Labs/tabpfn_3_5')
    assert info['gated'] is False
    name='tabpfn-v3.5-20260909.safetensors'
    source=hf_hub_download(info['repo'],filename=name,revision=info['revision'],cache_dir=OUT/'.models')
    with Path(source).open('rb') as a,new_path('weights/'+name).open('xb') as b:shutil.copyfileobj(a,b)
    path=OUT/'weights'/name
    assert sha(path)==sha(source)
    json_new('foundation/tabpfn_full_weights.json',dict(repo=info['repo'],revision=info['revision'],path=str(path),
        sha256=sha(path),license='Same noncommercial academic evaluation license as Fast model',
        reason='Full3.5 vs Fast comparison; do not infer full-model performance from reduced Fast model alone'))
    print('Full TabPFN3.5 ready',path.stat().st_size,flush=True)


if __name__=='__main__':main()
