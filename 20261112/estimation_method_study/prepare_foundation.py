"""Public model metadata/download only; never sends participant data."""
from research import *
from huggingface_hub import HfApi, hf_hub_download
import importlib.metadata, inspect
from tabicl import TabICLRegressor
os.environ['HF_HUB_CACHE'] = str(OUT / '.models')
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '30'
os.environ['HF_HUB_ETAG_TIMEOUT'] = '10'


def main():
    api = HfApi()
    observations = []
    revisions={'Prior-Labs/tabpfn_3_5':'06bf2ba35c80a92a3b9abb436b99cf49e7a0365e',
               'jingang/TabICL':'4dcd344ece2c00be9e831fdd35bed57b5ad83e19'}
    for repo in ['Prior-Labs/tabpfn_3_5', 'jingang/TabICL']:
        try:
            info = api.model_info(repo, revision=revisions[repo], files_metadata=True, timeout=15)
            observations.append(dict(repo=repo, revision=info.sha, gated=info.gated,
                files=[dict(name=x.rfilename, size=x.size) for x in info.siblings]))
        except Exception as ex:
            observations.append(dict(repo=repo, error=type(ex).__name__, message=str(ex)[:350]))
    json_new('foundation/public_metadata.json', observations)
    info = next(r for r in observations if r['repo'] == 'jingang/TabICL')
    if 'revision' not in info:
        raise RuntimeError('Could not verify public TabICL revision')
    name = 'tabicl-regressor-v2-20260212.ckpt'
    path = hf_hub_download('jingang/TabICL', filename=name, revision=info['revision'], cache_dir=OUT / '.models')
    json_new('foundation/regressor_weights.json', dict(repo='jingang/TabICL', revision=info['revision'],
        path=str(path), sha256=sha(path), package=importlib.metadata.version('tabicl'),
        checkpoint=name, signature=str(inspect.signature(TabICLRegressor.predict)),
        external_inference=False, notes='Public weights downloaded. No audio/transcripts/features/labels sent.'))
    print('Regressor ready', name, Path(path).stat().st_size, 'bytes', inspect.signature(TabICLRegressor.predict), flush=True)


if __name__ == '__main__':
    main()
