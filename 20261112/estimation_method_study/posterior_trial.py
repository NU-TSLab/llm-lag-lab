"""Classify original score intervals using predictive mass rather than only mean score."""
from research import *
from methods import MethodStudy, CONFIG, class_from_score
import socket
sys.path.insert(0,str(OUT/'vendor'))
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TABPFN_NO_BROWSER='1',
    TABPFN_MODEL_CACHE_DIR=str(OUT/'.models'),XDG_CACHE_HOME=str(OUT/'runtime_cache'))
import torch
from tabpfn import TabPFNRegressor
from tabicl import TabICLRegressor


def main():
    pfn=json.loads((OUT/'foundation/tabpfn_local_checkpoint.json').read_text())
    icl=json.loads((OUT/'foundation/regressor_weights.json').read_text())
    assert sha(pfn['path'])==pfn['sha256'] and sha(icl['path'])==icl['sha256']
    torch.set_num_threads(2)
    attempts=[]
    def blocked(*a,**k):
        attempts.append('blocked socket');raise RuntimeError('Network disabled for inference')
    socket.socket.connect=blocked
    levels=np.linspace(.005,.995,100).tolist()
    models={
      'tabpfn35fast':TabPFNRegressor(n_estimators=4,model_path=pfn['path'],device='cpu',random_state=42,n_preprocessing_jobs=1),
      'tabiclv2':TabICLRegressor(n_estimators=4,model_path=icl['path'],allow_auto_download=False,
        checkpoint_version=icl['checkpoint'],device='cpu',n_jobs=2,use_amp=False,random_state=42)}
    s=MethodStudy();rows=[];choices=[];start=time.monotonic()
    json_new('posterior/protocol.json',dict(class_intervals=[36,56],
        rationale='Squared-error optimal mean-score prediction is not generally optimal for class accuracy. Integrate posterior mass over existing intervals.',
        tabpfn='Exact predictive CDF at36/56',tabicl='100 equal-probability quantile midpoints; CDF resolution .01',
        regression_target='official score',class_target='original person P',boundary_tuning=False,
        GP_selection='Training-person LOPO MacroF1 for interval-mass classifier; compare mean-score estimator separately'))
    for scope in ['old20_to_new8','old20_LOPO','all28_LOPO']:
        for fold,(train,test) in enumerate(s.d.splits(scope)):
            for family in ['text','audio','fusion']:
                x=s.matrix(train,family);tr=list(train)
                for name,model in models.items():
                    model.fit(x[tr],s.scores[tr])
                    for person in test:
                        if name=='tabpfn35fast':
                            out=model.predict(x[[person]],output_type='full')
                            criterion,logits=out['criterion'],out['logits']
                            cdf=[]
                            for boundary in [36.,56.]:
                                cdf.append(float(criterion.cdf(logits,torch.tensor([boundary],dtype=torch.float64)).reshape(-1)[0]))
                            mean=float(out['mean'][0]);median=float(out['median'][0])
                        else:
                            out=model.predict(x[[person]],output_type=['mean','median','quantiles'],alphas=levels)
                            q=np.asarray(out['quantiles']).reshape(-1)
                            assert len(q)==100
                            cdf=[float((q<b).mean()) for b in [36.,56.]]
                            mean=float(out['mean'][0]);median=float(out['median'][0])
                        prob=np.array([cdf[0],cdf[1]-cdf[0],1-cdf[1]])
                        assert np.isfinite(prob).all() and prob.min()>-1e-7 and np.isclose(prob.sum(),1)
                        prob=np.maximum(prob,0);prob/=prob.sum()
                        for variant,pp in [('interval_mass',prob),('mean_cut',np.eye(3)[class_from_score([mean])[0]]),
                                           ('median_cut',np.eye(3)[class_from_score([median])[0]])]:
                            rows.append(dict(scope=scope,family=family,method=name+'_'+variant,stage='fixed',
                                participant_id=s.d.ids[person],cohort=s.d.cohort[person],truth=LABELS[s.y[person]],
                                predicted=LABELS[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2],
                                score_mean=mean,score_median=median,actual_score=s.scores[person]))
                gp_candidates=[]
                for config in range(len(CONFIG['gp_score'])):
                    pred=[]
                    for person in train:
                        inner=tuple(p for p in train if p!=person)
                        pred.append(s.predict(inner,family,'gp_score',config)['values'][person].argmax())
                    mm=metric(s.y[tr],pred)
                    gp_candidates.append(dict(config=config,**mm))
                best=max(gp_candidates,key=lambda r:(r['macro_f1'],r['balanced_accuracy'],r['accuracy'],-r['config']))
                for stage,config in [('fixed',0),('nested',best['config'])]:
                    out=s.predict(train,family,'gp_score',config)
                    for person in test:
                        pp=out['values'][person]
                        rows.append(dict(scope=scope,family=family,method='gp_interval_mass',stage=stage,
                            participant_id=s.d.ids[person],cohort=s.d.cohort[person],truth=LABELS[s.y[person]],
                            predicted=LABELS[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2],
                            score_mean=out['scores'][person],score_median=out['scores'][person],actual_score=s.scores[person]))
                choices.append(dict(scope=scope,fold=fold,family=family,GP_config=best['config'],
                    train_people=';'.join(s.d.ids[p] for p in train),test_people=';'.join(s.d.ids[p] for p in test)))
            if (fold+1)%7==0 or scope=='old20_to_new8':
                print('posterior mass',scope,fold+1,'seconds',round(time.monotonic()-start,1),flush=True)
    f=pd.DataFrame(rows);summary=[]
    for key,z in f.groupby(['scope','stage','family','method']):
        summary.append(dict(zip(['scope','stage','family','method'],key),**metric([LABELS.index(x) for x in z.truth],
            [LABELS.index(x) for x in z.predicted])))
    csv_new('posterior/predictions.csv',rows);csv_new('posterior/metrics.csv',summary);csv_new('posterior/choices.csv',choices)
    json_new('posterior/validation.json',dict(seconds=time.monotonic()-start,network_attempts=attempts,
        no_cutoff_tuning=True,no_heldout_labels_in_fit=True))
    print(pd.DataFrame(summary).query("scope=='old20_to_new8' and family=='fusion'")
        [['method','stage','correct','macro_f1']].to_string(index=False),flush=True)


if __name__=='__main__':main()
