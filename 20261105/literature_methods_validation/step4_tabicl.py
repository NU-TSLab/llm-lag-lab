"""Same participant-level feature table, fixed LR vs TabICLv2. No remote inference."""
import os
os.environ['HF_HUB_DISABLE_TELEMETRY']='1';os.environ['HF_HUB_DISABLE_XET']='1'
from common import *
from experiment import Experiment,paired_comparisons
from step3_evaluate import register
import argparse,importlib.metadata,torch
from huggingface_hub import HfApi,hf_hub_download
from tabicl import TabICLClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import make_pipeline
O=OUT/'step4';O.mkdir(exist_ok=True)
CHECKPOINT='tabicl-classifier-v2-20260212.ckpt'
def weights():
    repo='jingang/TabICL';record=O/'weights.json'
    prior=json.loads(record.read_text()) if record.exists() else None
    revision=prior['revision'] if prior else HfApi().model_info(repo).sha
    p=hf_hub_download(repo,filename=CHECKPOINT,revision=revision,cache_dir=OUT/'.models')
    if prior:assert prior['sha256']==a.m.sha256(Path(p)), 'Checkpoint hash changed'
    dump(dict(repo=repo,revision=revision,checkpoint=CHECKPOINT,sha256=a.m.sha256(Path(p))),O/'weights.json')
    return p
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--download-only',action='store_true');parser.add_argument('--pilot',action='store_true');args=parser.parse_args()
    path=weights()
    if args.download_only:return
    if not (OUT/'step3/evaluation/validation.json').exists():raise RuntimeError('Finish step 3 before step 4 inference')
    torch.set_num_threads(2)
    e=Experiment();register(e,True)
    # One fixed original table and one predeclared extended table, not best-test selection.
    views=[('text','relative_all','text'),('audio_original','relative_all','audio'),
           ('fusion_original','relative_all','fusion'),('fusion_extended','separate_valid__both','fusion')]
    rows=[];audits=[]
    tfm=TabICLClassifier(n_estimators=8,checkpoint_version=CHECKPOINT,model_path=path,allow_auto_download=False,
                        device='cpu',n_jobs=2,use_amp=False,random_state=42)
    sources=[OUT/'step3/answer_position_features.csv',OUT/'step3/answer_rhythm_features.csv',a.r.OUT/'input_snapshot.csv']
    hashes={str(p.relative_to(ROOT)):a.m.sha256(p) for p in sources}
    dump(dict(model='TabICLv2',package=importlib.metadata.version('tabicl'),checkpoint=CHECKPOINT,ensemble=8,seed=42,
        primary_unit='one participant = mean of the same six answer feature rows, for BOTH classifiers',
        views=views,LR='L2 C=.1 class_weight balanced, fixed (not newly tuned)',
        shared_preprocessing='training-only question medians before per-person mean; training-only median imputation and RobustScaler after mean',
        important_difference='TabICL has additional internal ensemble/normalization and no same balanced-class penalty as LR; compare complete fixed estimators, not isolated boundary geometry',
        new8='infer one query participant at a time with old20 context; no other new participant in context',
        no_hyperparameter_selection=True,source_hashes=hashes,external_data_transmission=False),O/'protocol.json')
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for k,(train,test) in enumerate(splits(e.meta,scope)):
            train=sorted(train);test=sorted(test);assert not set(train)&set(test)
            yy=e.meta.loc[train,'true_label'].to_numpy()
            for view,rep,mode in views:
                xx=e.inputs(train,rep,mode)
                def person(ids):
                    result=[]
                    for pid in ids:
                        block=xx[e.g['who']==pid];count=np.isfinite(block).sum(0)
                        result.append(np.divide(np.nansum(block,axis=0),count,out=np.full(block.shape[1],np.nan),where=count>0))
                    return np.array(result)
                xtrain=person(train);xtest=person(test)
                prep=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),RobustScaler()).fit(xtrain)
                xt=prep.transform(xtrain);xq=prep.transform(xtest)
                lr=a.m.classifier().named_steps['logisticregression'].fit(xt,yy)
                lp=lr.predict_proba(xq)[:,[list(lr.classes_).index(v) for v in LABELS]]
                rows.extend(probrows(scope,'LR_'+view,test,lp,e.meta))
                tfm.fit(xt,yy)
                for pid,q in zip(test,xq):
                    pp=tfm.predict_proba(q[None,:])[:,[list(tfm.classes_).index(v) for v in LABELS]]
                    rows.extend(probrows(scope,'TabICL_'+view,[pid],pp,e.meta))
                    audits.append(dict(scope=scope,view=view,participant_id=pid,n_train=len(train),n_features=xt.shape[1],
                        train_ids=';'.join(train),test_context_size=1,train_array_sha256=__import__('hashlib').sha256(xt.tobytes()).hexdigest()))
                if args.pilot:
                    save(rows,O/'pilot_predictions.csv');log('STEP4 PILOT DONE');return
            save(rows,O/'predictions.csv');save(audits,O/'fold_audit.csv')
            if (k+1)%3==0 or scope=='old20_to_new8':log(f'TabICL {scope} {k+1}')
    pred=pd.DataFrame(rows);save(summarize(pred),O/'metrics.csv')
    # Pairwise differences on identical person-level tables.
    comparisons=[]
    for view,_,_ in views:
        pair=pred[pred.method.isin(['LR_'+view,'TabICL_'+view])].copy()
        pair['method']=pair.method.map({'LR_'+view:'text','TabICL_'+view:'TabICL_'+view})
        z=paired_comparisons(pair);z['reference']='LR_'+view;comparisons.append(z)
    save(pd.concat(comparisons),O/'paired_classifier_comparisons.csv')
    assert all(a.m.sha256(ROOT/p)==h for p,h in hashes.items())
    dump(dict(seconds=time.monotonic()-START,source_hashes_unchanged=True,participant_disjoint=True,
        no_new8_query_batch_context=True,shared_input_preprocessing=True,
        versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','torch','tabicl','transformers']}),O/'validation.json')
    log('STEP4 DONE');print(summarize(pred).to_string(index=False))
if __name__=='__main__':main()
