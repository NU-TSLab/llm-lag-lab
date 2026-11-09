"""Read-only verification; creates traceability/QC only as exclusive new files."""
from pathlib import Path
import sys,os,json,hashlib
sys.dont_write_bytecode=True;os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    dest=Path(sys.argv[1]).resolve();dest.relative_to(OUT/'outputs')
    labels=pd.read_csv(dest/'新規_回答内容ラベル168.csv');p=pd.read_csv(dest/'answer_predictions.csv');fold=pd.read_csv(dest/'fold_audit.csv')
    assert len(labels)==168 and labels.groupby('participant_id').size().eq(6).all()
    assert labels.groupby(['participant_id','question_id']).size().eq(1).all()
    for r in fold.itertuples():assert not set(r.train_people.split(';'))&set(r.test_people.split(';'))
    ref=labels.set_index(['participant_id','question_id']).answer_label
    for r in p.itertuples():assert r.truth==ref.loc[(r.participant_id,r.question_id)]
    model=p[p['mode'].isin(['text','audio','fusion'])]
    assert np.isfinite(model[['p_low','p_mid','p_high']]).all().all()
    assert np.allclose(model[['p_low','p_mid','p_high']].sum(1),1)
    predicted=np.array(['低','中','高'])[model[['p_low','p_mid','p_high']].to_numpy().argmax(1)]
    assert np.array_equal(predicted,model.predicted.to_numpy())
    for _,g in p.groupby(['evaluation_type','evaluation','mode']):assert g.groupby('participant_id').size().eq(6).all()
    for r in pd.read_csv(dest/'protected_input_hashes.csv').itertuples():assert sha(Path(r.path))==r.sha256
    reverse={v:k for k,v in json.loads((ROOT/'20261022/onset_fluency_validation/private/id_map.json').read_text()).items()}
    traced=labels.copy();traced.insert(1,'original_participant_id',traced.participant_id.map(reverse))
    traced.insert(3,'answer_audio_filename',traced.original_participant_id+'_'+traced.question_id+'.wav')
    target=dest/'回答ラベル_ファイル名対応付き.csv';assert not target.exists()
    with target.open('x',encoding='utf-8-sig',newline='') as f:traced.to_csv(f,index=False)
    qc=dict(label_rows=168,all_model_predictions_match_argmax=True,all_targets_match_frozen_new_labels=True,
        all_folds_disjoint_people=True,existing_inputs_hashes_reverified=True,
        additional_output='回答ラベル_ファイル名対応付き.csv',no_original_file_operations=True)
    target=dest/'final_verification.json';assert not target.exists()
    with target.open('x',encoding='utf-8') as f:json.dump(qc,f,ensure_ascii=False,indent=2)
    print(json.dumps(qc,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
