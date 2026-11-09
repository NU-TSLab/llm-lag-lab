from common import *

def main():
    d=Data();profiles=pd.read_csv(OUT/'labels/profiles.csv').set_index(['participant_id','question_id'])
    families=['question_only','question_text','question_fusion','question_fusion_activity','question_fusion_temporal5']
    rows=[];choices=[];scores=[];start=time.monotonic()
    for profile in ['technical_strict','core_tolerant','prior_ai']:
        y=np.array([LABELS.index(profiles.loc[(p,q),profile]) for p,q in zip(d.frame.participant_id,d.frame.question_id)])
        e=Evaluator(d,y)
        for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
            for nested in [False,True]:
                rr,cc=e.evaluate(scope,families,nested)
                for r in rr:r['profile']=profile
                for c in cc:c['profile']=profile
                rows+=rr;choices+=cc
        for r in e.inner:r['profile']=profile
        scores+=e.inner;print(f'label profile {profile} complete, {time.monotonic()-start:.1f}s',flush=True)
    p=pd.DataFrame(rows);metricrows=[]
    for keys,g in p.groupby(['profile','scope','stage','family']):metricrows.append(dict(zip(['profile','scope','stage','family'],keys),**metric([LABELS.index(x) for x in g.truth],[LABELS.index(x) for x in g.predicted])))
    csv_new('sensitivity/label_predictions.csv',p);csv_new('sensitivity/label_metrics.csv',metricrows);csv_new('sensitivity/label_choices.csv',choices);csv_new('sensitivity/label_inner_scores.csv',scores)
    print(pd.DataFrame(metricrows).query("scope=='all28_LOPO' and stage=='nested'")[['profile','family','correct','n','macro_f1']].to_string(index=False))
if __name__=='__main__':main()
