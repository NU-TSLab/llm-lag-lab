"""Exhaustive, post-hoc search of three-class cutoffs on uniform written scores."""
import argparse
from itertools import combinations
import json
from pathlib import Path

from lopo32_evaluate import LABEL, OUT, PROB, fit_modes, labels, save
from lopo32_new_features import sha
import numpy as np
import pandas as pd


MODES=('text','audio','early','late')


def get_inputs(source):
    x=pd.read_csv(source/'paper_item_matrix_anonymous.csv').set_index('participant_id',verify_integrity=True)
    q=x[[f'Q{i}' for i in range(1,26)]].to_numpy(float)
    assert q.shape==(32,25) and np.isin(q,[0,1]).all()
    s=(q.sum(1)*4).astype(int)
    d=pd.read_csv(source/'features_192_answers.csv').sort_values(['participant_id','question_id']).reset_index(drop=True)
    assert list(d.participant_id.unique())==list(x.index) and len(d)==192
    assert d.groupby('participant_id').size().eq(6).all() and d.groupby('participant_id').question_id.nunique().eq(6).all()
    assert d.iloc[::6].cohort.eq('added4').tolist()==([False]*28+[True]*4)
    return d,s


def search_cohort(d, scores, known):
    n_people=len(scores)
    ids=d.participant_id.unique()
    fold=np.arange(n_people); values=np.sort(np.unique(scores))
    # For a < c split, all integer cutoffs from predecessor + 1 through successor
    # are identical. Search each distinct nonempty partition once.
    gaps=list(zip(values[:-1]+1,values[1:]))
    lookup=known.query('scope==@scope').set_index(['participant_id','mode']) if (scope:='legacy28' if n_people==28 else 'fixed32') else None
    rows=[];cms=[];prs=[];cache={};baseline=[]
    for idx,((ll,lu),(hl,hu)) in enumerate(combinations(gaps,2),1):
        lower=int((ll+lu)//2);upper=int((hl+hu)//2)
        y=labels(scores,[lower,upper]);size=np.bincount(y,minlength=3)
        is_ref=ll<=36<=lu and hl<=56<=hu
        equal_width=ll<=34<=lu and hl<=67<=hu
        assert size.min()>0 and np.array_equal(y,labels(scores,[ll,hu])) and np.array_equal(y,labels(scores,[lu,hl]))
        table=np.empty((len(MODES),n_people,3),float)
        for i,pid in enumerate(ids):
            train=fold!=i;test=~train
            key=(i,tuple(y[train]));fit=cache.get(key)
            if fit is None:
                out,_=fit_modes(d,train,test,y);fit=np.stack([out[m][0] for m in MODES]);cache[key]=fit
            table[:,i]=fit
            if is_ref:
                for j,m in enumerate(MODES):
                    t=lookup.loc[(pid,m)];assert t.truth==LABEL[y[i]]
                    np.testing.assert_allclose(fit[j],t[PROB].to_numpy(float),atol=1e-10,rtol=0)
        key0=dict(n_people=n_people,partition=idx,lower=lower,upper=upper,
                    lower_min=int(ll),lower_max=int(lu),upper_min=int(hl),upper_max=int(hu),
                    equivalent_integer_pairs=int((lu-ll+1)*(hu-hl+1)),is_36_56=bool(is_ref),is_34_67=bool(equal_width))
        for j,mode in enumerate(MODES):
            model=table[j];pr=model.argmax(1)
            cm=np.bincount(3*y+pr,minlength=9).reshape((3,3));diag=cm.diagonal();f1=2*diag/(cm.sum(0)+size)
            assert cm.sum()==n_people and np.allclose(model.sum(1),1)
            keys=dict(**key0,mode=mode)
            row=dict(**keys,n_low=int(size[0]),n_mid=int(size[1]),n_high=int(size[2]),smallest_class=int(size.min()),
                        correct=int(diag.sum()),accuracy=float(diag.sum()/n_people),macro_f1=float(f1.mean()),
                        uar=float(np.mean(diag/size)),low_correct=int(diag[0]),mid_correct=int(diag[1]),high_correct=int(diag[2]))
            rows.append(row)
            if is_ref:baseline.append(row)
            for i,k in np.ndindex(3,3):cms.append(dict(**keys,truth=LABEL[i],predicted=LABEL[k],count=int(cm[i,k])))
            for i,pid in enumerate(ids):
                prs.append(dict(**keys,participant_id=pid,score=int(scores[i]),truth=LABEL[y[i]],predicted=LABEL[pr[i]],
                                correct=bool(pr[i]==y[i]),**dict(zip(PROB,model[i]))))
    assert len(baseline)==4
    assert len(rows)==len(gaps)*(len(gaps)-1)//2*len(MODES)
    print(f'{n_people} people: {len(rows)//len(MODES)} distinct label partitions, {len(cache)} distinct fits; fixed reference reproduced',flush=True)
    return rows,cms,prs


def best(raw):
    winners=[]
    for n,g in raw.groupby('n_people'):
        for min_n in [1,3,5]:
            pool=g[g.smallest_class.ge(min_n)]
            assert not pool.empty
            for model in [*MODES,'all']:
                subset=pool if model=='all' else pool[pool['mode'].eq(model)]
                k=subset.correct.max();top=subset[subset.correct.eq(k)].sort_values(['macro_f1','uar','partition','mode'],ascending=[False,False,True,True])
                for ranking,(_,r) in enumerate(top.iterrows(),1):
                    winners.append(dict(min_per_class=min_n,among_modes=model,rank_by_macro_f1=ranking,**r.to_dict()))
    return pd.DataFrame(winners)


def main(source,out):
    files=[source/f'{k}.csv' for k in ('features_192_answers','paper_item_matrix_anonymous','participant_probabilities')]
    assert not out.exists()
    initial={p:sha(p) for p in files}; d,s=get_inputs(source)
    known=pd.read_csv(files[-1]);rows=[];cms=[];prs=[]
    for n in (28,32):
        data,matrix,probs=search_cohort(d.iloc[:n*6].reset_index(drop=True),s[:n],known)
        rows.extend(data);cms.extend(matrix);prs.extend(probs)
    assert all(sha(p)==v for p,v in initial.items())
    results=pd.DataFrame(rows);wins=best(results)
    out.mkdir(parents=True,exist_ok=False)
    for name,z in [('boundary_metrics',results),('best_boundaries',wins),('confusion_matrices',cms),('predictions',prs)]:
        save(z,out/f'{name}.csv')
    (out/'protocol.json').write_text(json.dumps(dict(n_groups=[28,32],scoring='25 items × fixed 4 points',
        rule='low < lower; middle [lower, upper); high >= upper',
        search='Every nonempty contiguous partition of distinct observed uniform scores into three classes; one representative per equivalent integer interval.',
        modes=list(MODES),fusion='Preexisting person-level 50:50 rule; weight not tuned',
        best='Maximize correct count, retain ties; Macro-F1 then UAR used only to order ties.',
        minima_examined=[1,3,5],source_results_not_changed=True,baseline_36_56_reproduced=True,
        caution='Intentional post-hoc selection on these evaluations; targets change with the cutoffs; not an independent test.'),ensure_ascii=False,indent=2))
    keys=['n_people','min_per_class','among_modes','mode','lower','upper','lower_min','lower_max','upper_min','upper_max',
          'correct','macro_f1','n_low','n_mid','n_high','low_correct','mid_correct','high_correct']
    print(wins.query('rank_by_macro_f1==1')[keys].round(4).to_string(index=False))
    print('REFERENCE AND EQUAL-WIDTH\n',results[results.is_36_56|results.is_34_67][['n_people','is_36_56','mode','correct','macro_f1']].round(4).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=OUT/'results');p.add_argument('--out',type=Path,default=OUT/'exploratory_cutoff_search');a=p.parse_args();main(a.source,a.out)
