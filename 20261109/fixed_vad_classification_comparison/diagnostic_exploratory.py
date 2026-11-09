"""Post-hoc, measurement-only factorial diagnosis; no best-setting adoption."""
from pathlib import Path
import itertools,json
import run_comparison as m
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent/'exploratory_feature_swaps'

def main():
    OUT.mkdir(exist_ok=True);m.a.r.init()
    f=pd.read_csv(m.OUT/'recording_features.csv')
    energy=f[f.condition=='energy_current'].sort_values('recording')[m.F].to_numpy()
    rv=f[f.condition=='rvad_native'].sort_values('recording')[m.F].to_numpy()
    people=[];answers=[];folds=[]
    for bits in itertools.product([0,1],repeat=3):
        name='swap_'+''.join(map(str,bits));v=energy.copy()
        for j,b in enumerate(bits):
            if b:v[:,j]=rv[:,j]
        aa,pp,ff=m.infer(v,name,('audio','fusion'));people.append(pp);answers.append(aa);folds+=ff
    p=pd.concat(people,ignore_index=True);a=pd.concat(answers,ignore_index=True);metrics=m.a.summarize(p)
    effects=[]
    for ev in m.a.r.EVALS:
        for mode in ['audio','fusion']:
            q=metrics[(metrics.evaluation==ev)&(metrics['mode']==mode)].set_index('condition')
            for j,feature in enumerate(m.F):
                delta=[]
                for bits in itertools.product([0,1],repeat=3):
                    if bits[j]:continue
                    changed=list(bits);changed[j]=1
                    old='swap_'+''.join(map(str,bits));new='swap_'+''.join(map(str,changed))
                    delta.append(int(q.loc[new,'correct'])-int(q.loc[old,'correct']))
                effects.append(dict(evaluation=ev,mode=mode,feature=feature,mean_correct_change=float(np.mean(delta)),
                    minimum_change=min(delta),maximum_change=max(delta),positive_contexts=sum(x>0 for x in delta),negative_contexts=sum(x<0 for x in delta),contexts=4))
    for name,df in [('participant_predictions.csv',p),('answer_probabilities.csv',a),('metrics.csv',metrics),('factor_effects.csv',pd.DataFrame(effects)),('fold_audit.csv',pd.DataFrame(folds))]:
        df.to_csv(OUT/name,index=False,encoding='utf-8-sig')
    primary=pd.read_csv(m.OUT/'classification_metrics.csv')
    for swap,condition in [('swap_000','energy_current'),('swap_111','rvad_native')]:
        x=metrics[metrics.condition==swap].set_index(['evaluation','mode']).sort_index()
        y=primary[primary.condition==condition].set_index(['evaluation','mode']).sort_index()
        assert x.correct.equals(y.correct)
    (OUT/'validation.json').write_text(json.dumps(dict(posthoc_exploratory=True,conditions=8,
        endpoint_results_reproduced=True,swapped_on_both_answer_and_baseline=True,
        new_final_spec_selected=False),indent=2),encoding='utf-8')
    print(metrics[(metrics.evaluation=='all28_LOPO')&(metrics['mode']=='fusion')][['condition','correct','macro_f1']].to_string(index=False))
    print(pd.DataFrame(effects).query("evaluation=='all28_LOPO' and mode=='fusion'").to_string(index=False))
if __name__=='__main__':main()
