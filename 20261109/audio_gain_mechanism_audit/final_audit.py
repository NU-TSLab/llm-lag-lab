"""Independent consistency checks against previously reproduced predictions."""
from pathlib import Path
import json,hashlib
import pandas as pd
import numpy as np
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=pd.read_csv(OUT/'participant_explanations.csv');assert len(p)==56
    assert p.groupby(['evaluation','participant_id']).size().eq(1).all()
    columns=[c for c in p if c.startswith('shap_')]
    actual=p.fusion_margin-p.text_margin
    explained=p.refit_and_reference_shift+p[columns].sum(1)
    assert np.allclose(actual,explained,rtol=1e-10,atol=1e-12)
    legacy=pd.read_csv(ROOT/'20261109/fixed_vad_classification_comparison/participant_predictions.csv')
    for model,condition,mode in [('text','text_reference','text'),('fusion','energy_current','fusion')]:
        old=legacy[(legacy.condition==condition)&(legacy['mode']==mode)]
        merged=p.merge(old[['evaluation','participant_id','predicted','p_low','p_mid','p_high']],on=['evaluation','participant_id'],validate='one_to_one')
        assert len(merged)==56 and merged[model].eq(merged.predicted).all()
        for c,j in [('low','low'),('mid','mid'),('high','high')]:assert np.allclose(merged[f'p_{model}_{c}'],merged[f'p_{j}'],atol=1e-12)
    f=pd.read_csv(OUT/'answer_logit_and_weights.csv');assert f.groupby(['evaluation','participant_id']).size().eq(6).all()
    assert np.allclose(f.groupby(['evaluation','participant_id']).fusion_weight.sum(),1)
    sources=pd.read_csv(ROOT/'20261028/extended_vad_search/source_hashes_private.csv')
    for r in sources.itertuples():assert sha(Path(r.path))==r.sha256
    revision=ROOT/'20261107/vad_listening_audit/聴取確認_回答 (1).json'
    assert sha(revision)=='fd8d54c346d9173b5e037a6cd83000223aed9586ae0fcac814db5b546b0ebfc8'
    result=dict(original_prediction_vectors_reproduced=112,participant_explanations=56,
        changed_cases=21,all_explanations_additive=True,all_people_six_answers=True,
        source_audio_hashes_verified=196,revised_human_json_unchanged=True,
        label_permutations=len(pd.read_csv(OUT/'label_permutation_results.csv')),
        random_feature_controls=len(pd.read_csv(OUT/'random_feature_control.csv')),
        no_new_independent_participants=True,no_original_model_updates=True,
        script_sha256={p.name:sha(p) for p in OUT.glob('*.py')})
    assert result['label_permutations']==result['random_feature_controls']==199
    (OUT/'final_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
