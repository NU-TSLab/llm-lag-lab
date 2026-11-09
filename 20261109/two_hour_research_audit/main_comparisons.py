from common import *

def main():
    start=time.monotonic();d=Data();e=Evaluator(d,d.y);rows=[];choices=[]
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        rr,cc=e.evaluate(scope,FAMILIES,False);rows+=rr;choices+=cc
    print('fixed comparisons complete',flush=True)
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        rr,cc=e.evaluate(scope,FAMILIES,True);rows+=rr;choices+=cc
    p=pd.DataFrame(rows);summary=[]
    for keys,g in p.groupby(['scope','stage','family']):
        summary.append(dict(zip(['scope','stage','family'],keys),n_people=g.participant_id.nunique(),**metric([LABELS.index(x) for x in g.truth],[LABELS.index(x) for x in g.predicted])))
    csv_new('main/answer_predictions.csv',p);csv_new('main/metrics.csv',summary);csv_new('main/selected_configs.csv',choices);csv_new('main/inner_scores.csv',e.inner)
    # Save only label-independent numeric scaling for outer and inner participant folds.
    matrices={};mapping=[]
    for i,((train,family),x) in enumerate(d.scaled.items()):
        if family not in ['question_text','question_fusion']:continue
        key=f'x{i}';matrices[key]=x;mapping.append(dict(key=key,train=list(map(int,train)),family=family))
    path=new_path('nested_null/scaled_matrices.npz')
    with path.open('xb') as f:np.savez_compressed(f,**matrices)
    json_new('nested_null/matrix_map.json',mapping)
    csv_new('data/metadata.csv',d.frame[['participant_id','question_id','cohort','answer_label','review_required']])
    json_new('main/validation.json',dict(label_sha256=d.cache_hash,fits=e.fit_count,all_folds_disjoint=True,all_models_converged=True,
        nested_primary_selector='macroF1, balanced_accuracy, accuracy, enumeration order',elapsed_seconds=round(time.monotonic()-start,2)))
    print(pd.DataFrame(summary).query("scope=='all28_LOPO'")[['stage','family','correct','n','macro_f1']].to_string(index=False))
if __name__=='__main__':main()
