from research import *
from huggingface_hub import hf_hub_download


def main():
    info = next(r for r in json.loads((OUT / 'foundation/public_metadata.json').read_text())
                if r['repo'] == 'Prior-Labs/tabpfn_3_5')
    if info.get('gated'):
        raise RuntimeError('Gated model: stop, do not accept terms or authenticate automatically')
    name = 'tabpfn-v3.5-fast-20260909.safetensors'
    path = hf_hub_download(info['repo'], filename=name, revision=info['revision'], cache_dir=OUT / '.models')
    license_path = hf_hub_download(info['repo'], filename='LICENSE', revision=info['revision'], cache_dir=OUT / '.models')
    json_new('foundation/tabpfn_weights.json', dict(repo=info['repo'], revision=info['revision'],
        path=str(path), sha256=sha(path), license_path=str(license_path),
        license_url='https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE',
        checkpoint=name, purpose='Noncommercial academic evaluation only',
        external_inference=False, user_data_uploaded=False))
    print('TabPFN-3.5-Fast public weights ready', Path(path).stat().st_size, flush=True)


if __name__ == '__main__':
    main()
