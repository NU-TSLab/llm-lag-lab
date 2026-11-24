"""Check all position mappings; compare a prespecified middle-F1 subset selector."""
from run import HERE,ROOT,M,Q,SETS,MODES,FAMILIES,SCOPES,excluded,shorten,refit,prepare,init,pool
from summarize import metrics
import numpy as np
import pandas as pd
import json
from sklearn.metrics import f1_score

def main():
    init(); y=M.G['weighted'];src=json.loads((HERE/'protocol.json').read_text())['source_sha256'];assert all(M.digest(ROOT/p)==v for p,v in src.items())
    with np.load(HERE/'nested_inner_predictions.npz') as z:pairs=z['pairs'];innerp=z['probabilities']
    look={tuple(x):i for i,x in enumerate(pairs)};assert len(look)==378
    saved=pd.read_csv(HERE/'nested_lopo_choices.csv');choices=[]
    with np.load(HERE/'train27_test1_predictions.npz') as z:nested=z['probabilities'][:,:,:,2,0];ids=z['person_ids'];te=z['test_people'].ravel()
    for i,held in enumerate(te):
        tr=np.setdiff1d(np.arange(28),held)
        assert not np.any(tr==held)
        vals=np.stack([innerp[look[tuple(sorted((held,person)))],:,:,int(person>held)] for person in tr],axis=2).argmax(-1)
        for h,mode in enumerate(MODES):
            for size,no in [('all',range(22)),('five',range(1,7)),('four',range(7,22))]:
                def sc(k,avg):return f1_score(y[tr],vals[h,k],labels=[1] if avg=='mid' else [0,1,2],average='macro',zero_division=0)
                kw={k:(sc(k,'mid'),sc(k,'macro')) for k in no}
                bymacro=max(no,key=lambda k:(kw[k][1],len(SETS[k]),-k))
                q=saved[(saved.participant==ids[held])&(saved['mode']==mode)&(saved.size_policy==size)].iloc[0]
                assert q.kept==shorten(SETS[bymacro]) and int(q.pred)==int(nested[i,h,bymacro].argmax())
                k=max(no,key=lambda k:(kw[k][0],kw[k][1],len(SETS[k]),-k));pred=int(nested[i,h,k].argmax());base=int(nested[i,h,0].argmax());
                choices.append(dict(id=ids[held],mode=mode,size_policy=size,kept=shorten(SETS[k]),removed=excluded(SETS[k]),inner_middle_f1=kw[k][0],truth=int(y[held]),prediction=pred,baseline=base))
    c=pd.DataFrame(choices);M.csv(HERE/'中F1で選択したLOPO個人結果.csv',c);m=[]
    for (mode,size),g in c.groupby(['mode','size_policy']):m.append(dict(mode=mode,size_policy=size,**metrics(g.truth.to_numpy(),g.prediction.to_numpy(),g.baseline.to_numpy())))
    M.csv(HERE/'中F1で選択したLOPO.csv',m)
    refs=0
    for scope in SCOPES:
        with np.load(HERE/f'{scope}_predictions.npz') as z:
            te=z['test_people'];tr=z['train_people'];p=z['probabilities'];
        for i in sorted(set([0,len(te)//2,len(te)-1])):
            for j in (0,1,6,7,13,21):
                a=refit(tr[i],te[i],SETS[j],FAMILIES);np.testing.assert_allclose(pool(a),p[i,1,j],atol=1e-12);refs+=len(FAMILIES)
    tr=np.arange(22);te=np.arange(22,28);j=SETS[-1];ix,_,a=prepare(tr,te,j);before=a[ix].copy()
    g=M.G;held=g['rows'][te].ravel();train_omitted=g['rows'][tr][:,[q for q in Q if q not in j]].ravel();changed=np.r_[held,train_omitted]
    for col in ('t','diff','absb'):g[col][changed]=1999
    _,_,after=prepare(tr,te,j);np.testing.assert_array_equal(before,after[ix]);
    M.write_json(HERE/'independent_check.json',dict(resampled_model_replays=refs,nested_macro_selection_rebuilt=True,source_values_unchanged=True,
        heldout_and_excluded_rows_do_not_affect_fitted_transforms=True))

if __name__=='__main__':main()
