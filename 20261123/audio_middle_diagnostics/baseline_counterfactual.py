"""Separate the arithmetic of speaker correction from retraining the classifier."""
from pathlib import Path
import importlib.util,sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('middlerun2',HERE/'run.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
sp=importlib.util.spec_from_file_location('middle_summary2',HERE/'summarize.py');s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)
import numpy as np

def main():
    m.init();sums=[];diagnosis=[]
    for scope in m.SCOPES:
        with np.load(HERE/f'{scope}_results.npz') as save:z={k:save[k] for k in save.files}
        ref=z['pred_all'][:,0,0,0];p0=ref.argmax(-1);y=z['truth'][:,0];te=z['test_people'];tr=z['train_people'];ids=z['person_ids']
        W=z['weights'][:,2];ox=z['input_scaled'];a=z['answer_values'];b=z['baseline'];eps=z['floor'][:,None,None,:]
        use=z['train_support'][:,0]>0
        mu=np.array([np.median(m.G['b'][m.G['rows'][t].ravel()],axis=0) for t in tr])[:,None,None,:]
        orig_raw=(a-b)/(np.abs(b)+eps);np.testing.assert_allclose(orig_raw,z['raw'][:,0],atol=1e-12)
        for feature,idx in [('both',slice(None)),('onset',0),('continuous',1)]:
            for control in ['numerator_baseline_typical','denominator_baseline_typical','all_baseline_typical']:
                numerator=a-(b if control=='denominator_baseline_typical' else mu)
                denominator=np.abs(b if control=='numerator_baseline_typical' else mu)+eps
                new=ox.copy();delta=(numerator/denominator-orig_raw)/z['relative_scale'][:,None,None,:]
                new[...,2:][...,idx]+=delta[...,idx]
                raw_logits=np.einsum('ftqi,fci->ftqc',new,z['coefficients'])+z['bias'][:,None,None,:]
                pp=np.zeros_like(z['answer'][:,2]);
                for i,present in enumerate(use):pp[i]=m.absent(np.flatnonzero(present),raw_logits[i])
                for source,w in [('fixed',W),('recompute',m.weight(pp))]:
                    final=m.pool(pp,w);pred=final.argmax(-1);sums.append(dict(scope=scope,feature=feature,control=control,weights=source,**s.metric(y,pred,p0,te)))
                    if scope=='train27_test1':
                        for k,j in np.ndindex(y.shape):
                            diagnosis.append(dict(scope=scope,feature=feature,control=control,weights=source,id=ids[te[k,j]],truth=int(y[k,j]),original=int(p0[k,j]),
                                                  prediction=int(pred[k,j]),middle_probability_original=float(ref[k,j,1]),middle_probability_after=float(final[k,j,1]),
                                                  typical_baseline_onset=float(mu[k,0,0,0]),typical_baseline_continuous=float(mu[k,0,0,1])))
        # Validate reconstruction without interventions, including binary folds with absent high class.
        raw_logits=np.einsum('ftqi,fci->ftqc',ox,z['coefficients'])+z['bias'][:,None,None,:]
        for i,present in enumerate(use):np.testing.assert_allclose(z['answer'][i,2],m.absent(np.flatnonzero(present),raw_logits[i]),atol=1e-12)
    m.csv(HERE/'baseline_computation_counterfactual.csv',sums);m.csv(HERE/'baseline_computation_lopo_cases.csv',diagnosis)
    print('Reference probabilities reproduced before intervention.',len(sums),len(diagnosis))

if __name__=='__main__':main()
