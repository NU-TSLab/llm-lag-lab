"""Read-only source-hash and cross-run checks; training-majority reference."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
import sklearn,scipy,librosa
O=Path(__file__).resolve().parent;R=O.parents[1]
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def main():
    manifest=pd.read_csv(R/'20261028/extended_vad_search/source_hashes_private.csv')
    ok=[digest(p)==h for p,h in zip(manifest.path,manifest.sha256)]
    assert all(ok)
    one=pd.read_csv(O/'01_metrics.csv');old=pd.read_csv(R/'20261029/run_mean_only/metrics.csv')
    assert one[(one.condition=='full_raw')&(one.scope=='old20_to_new8')].correct.iloc[0]==old[old.condition=='participant_first_raw'].correct.iloc[0]==7
    two=pd.read_csv(O/'02_metrics.csv');previous=pd.read_csv(R/'20261103/separation_validation/metrics.csv')
    for current,prior in [('nested_old20','nested_LOPO_old20'),('nested_all28','nested_LOPO_all28')]:
        assert two[two.condition==current].correct.iloc[0]==previous[previous.experiment==prior].correct.iloc[0]
    four=pd.read_csv(O/'04_metrics.csv');assert four[(four.condition=='legacy3_fusion3')&(four.scope=='all28_LOPO')].correct.iloc[0]==23
    assert four[(four.condition=='legacy3_fusion3')&(four.scope=='old20_to_new8')].correct.iloc[0]==4
    d=pd.read_csv(R/'20261028/extended_vad_search/input_snapshot.csv').drop_duplicates('participant_id').set_index('participant_id').sort_index()
    labels=['低','中','高'];oldids=d.index[d.cohort=='old20'].tolist();ids=d.index.tolist();newids=d.index[d.cohort=='new8'].tolist();rows=[]
    for scope,pop in [('old20_LOPO',oldids),('all28_LOPO',ids),('old20_to_new8',ids)]:
        for pid in (newids if scope=='old20_to_new8' else pop):
            tr=oldids if scope=='old20_to_new8' else [p for p in pop if p!=pid]
            counts=d.loc[tr,'true_label'].value_counts().reindex(labels,fill_value=0)
            yp=counts.idxmax();rows.append(dict(scope=scope,participant_id=pid,truth=d.loc[pid,'true_label'],predicted=yp,training_n=len(tr)))
    z=pd.DataFrame(rows);z.to_csv(O/'05_majority_baseline_predictions.csv',index=False,encoding='utf-8-sig')
    z['correct']=z.truth==z.predicted
    summary=z.groupby('scope').agg(n=('correct','size'),correct=('correct','sum'),accuracy=('correct','mean')).reset_index()
    summary.to_csv(O/'05_majority_baseline_metrics.csv',index=False,encoding='utf-8-sig')
    result=dict(source_audio_files_verified=len(ok),all_hashes_match=True,cross_run_checks='passed; 7/8 one-feature, both nested split results, 23/28 and4/8 legacy fusion',majority_tie_order=labels,warning='old20 LOPO majority=0 due to balanced low/high ties changing each leave-one-out; not general chance level',versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,librosa=librosa.__version__))
    (O/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2));print(summary.to_string(index=False))
if __name__=='__main__':main()
