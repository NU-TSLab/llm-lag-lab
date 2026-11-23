"""Independent metrics checks, fixed-set composition controls and VAD sensitivity summary."""
from pathlib import Path
import importlib.util,json,os,sys,itertools
os.environ['OPENBLAS_NUM_THREADS']='1';sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,f1_score,accuracy_score
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('middlerun',HERE/'run.py');M=importlib.util.module_from_spec(sp);sp.loader.exec_module(M)
sp2=importlib.util.spec_from_file_location('middlesummarize',HERE/'summarize.py');S=importlib.util.module_from_spec(sp2);sp2.loader.exec_module(S)

def summarize_part(y,p,ref,ids,where):
    return dict(**where,**S.metric(y,p,ref,ids))

def main():
    M.init();d=M.G['d'];agg=[];composition=[];checks=[];N=0
    for scope in M.SCOPES:
        with np.load(HERE/f'{scope}_results.npz') as zz:z={k:zz[k] for k in zz.files}
        pp=z['pred_all'];te=z['test_people'];tr=z['train_people'];y=z['truth'];ref=pp[:,0,0,0].argmax(-1);y0=y[:,0];high=z['train_support'][:,0,2]
        assert all(np.intersect1d(a,b).size==0 and len(set(a)|set(b))==28 for a,b in zip(tr,te))
        assert np.isfinite(pp).all() and (pp>=0).all() and np.allclose(pp.sum(-1),1)
        src=pd.read_csv(HERE/'primary_tables/metrics_all.csv');src=src[src.scope==scope].set_index(['scheme','config','aggregation'])
        for k,j,h in itertools.product(range(len(z['schemes'])),range(len(z['configs'])),range(2)):
            a=pp[:,k,j,h].argmax(-1);q=src.loc[z['schemes'][k],z['configs'][j],list(S.CONDITIONS)[h]]
            cc=confusion_matrix(y[:,k].ravel(),a.ravel(),labels=[0,1,2]);assert cc.tolist()==json.loads(q.cm)
            assert np.isclose(accuracy_score(y[:,k].ravel(),a.ravel()),q.acc)
            assert np.isclose(f1_score(y[:,k].ravel(),a.ravel(),labels=[0,1,2],average='macro',zero_division=0),q.macro_f1)
            N+=1
        for j,h in itertools.product(range(len(z['configs'])),range(2)):
            a=pp[:,0,j,h].argmax(-1)
            for n in [0,1,2]:
                keep=high==n
                if keep.any():composition.append(summarize_part(y0[keep],a[keep],ref[keep],te[keep],dict(scope=scope,config=z['configs'][j],aggregation=list(S.CONDITIONS)[h],train_high_people=n,folds=int(keep.sum()))))
        # Check data transforms independently through sklearn pipelines and legacy refit path.
        rng=np.random.default_rng(2026112305);picked=set(rng.choice(len(te),min(15,len(te)),replace=False).tolist());picked.update(np.flatnonzero(high==0).tolist()[:5]);mx=0.
        for f in picked:
            train,test,ix,tx=M.split(tr[f],te[f]);target=M.G['weighted']
            x=d.matrix(tuple(train),'fusion')[:,:4]
            np.testing.assert_allclose(x[tx],z['input_scaled'][f].reshape(-1,4),atol=1e-12)
            yfit=target[d.who[ix]];clf=M.old.ex.classifier(.1,'balanced').fit(x[ix],yfit)
            a=np.zeros((len(tx),3));a[:,clf.classes_]=clf.predict_proba(x[tx]);a=a.reshape(-1,6,3)
            err=float(abs(a-z['answer'][f,2]).max());mx=max(mx,err);assert err<1e-10
            assert np.isclose(z['weights'][f,2].sum(-1),1).all();d.matrices.clear()
        checks.append(dict(scope=scope,independent_refit_count=len(picked),max_answer_probability_error=mx,no_overlap=True))
        common={'scope':scope};
        # Raw / corrected quantities are measured in another script, here only paired prediction errors are compared.
        for vad in ['current','gap035','legacy']:
            if vad=='current':pred=pp[:,0].argmax(-1)
            else:
                with np.load(HERE/f'vad_{vad}_{scope}.npz') as aa:
                    pred=aa['pred'];np.testing.assert_array_equal(y0,aa['truth']);np.testing.assert_array_equal(te,aa['test_people'])
            for j,h in itertools.product(range(len(z['configs'])),range(2)):
                agg.append(summarize_part(y0,pred[:,j,h],pred[:,0,0],te,dict(**common,vad=vad,config=z['configs'][j],aggregation=list(S.CONDITIONS)[h])))
    M.csv(HERE/'vad_paired_sensitivity.csv',agg);M.csv(HERE/'train_high_composition_sensitivity.csv',composition)
    M.write_json(HERE/'independent_checks.json',dict(independent_sklearn_metric_rows=N,checks=checks))
    print('Independent checks:',N,checks,flush=True)

if __name__=='__main__':main()
