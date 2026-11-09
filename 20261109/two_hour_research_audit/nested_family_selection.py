"""Select the input/model family using training-inner scores, not the outer accuracy winner."""
from common import *

def source(origin):
    paths={
      'main':('main/answer_predictions.csv','main/selected_configs.csv','main/inner_scores.csv'),
      'length':('text_length/predictions.csv','text_length/choices.csv','text_length/inner_scores.csv'),
      'sparse':('text_control/predictions.csv','text_control/choices.csv','text_control/inner_scores.csv'),
      'rvad':('detector/predictions.csv','detector/choices.csv','detector/inner_scores.csv'),
      'ordinal':('ordinal/predictions.csv','ordinal/choices.csv','ordinal/inner_scores.csv'),
      'participant':('participant/predictions.csv','participant/choices.csv','participant/inner_scores.csv')}
    return tuple(pd.read_csv(OUT/p) for p in paths[origin])

def run(target,candidates):
    loaded={o:source(o) for o,f in candidates};data=Data();predictions=[];choices=[]
    # Family order is the deterministic tie breaker; treat sub-1e-12 numerical ties as ties.
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for fold,(train,test) in enumerate(data.splits(scope)):
            train_key=';'.join(data.ids[i] for i in sorted(train))
            scored=[]
            for order,(origin,family) in enumerate(candidates):
                prediction,chosen,inner=loaded[origin]
                cc=chosen[(chosen.scope==scope)&(chosen.nested==True)&(chosen.fold==fold)&(chosen.family==family)]
                assert len(cc)==1,(target,origin,family,scope,fold)
                config=int(cc.chosen.iloc[0]);rr=inner[(inner.train_people==train_key)&(inner.family==family)&(inner.config==config)].drop_duplicates()
                assert len(rr)==1,(target,origin,family,scope,fold,len(rr))
                row=rr.iloc[0];scored.append((round(row.macro_f1,12),round(row.balanced_accuracy,12),round(row.accuracy,12),-order,origin,family,config))
            best=max(scored);origin,family,config=best[-3:];prediction=loaded[origin][0]
            part=prediction[(prediction.scope==scope)&(prediction.stage=='nested')&(prediction.family==family)&prediction.participant_id.isin([data.ids[i] for i in test])].copy()
            assert len(part)==len(test)*(1 if target.startswith('participant') else 6)
            part['selection_target']=target;part['selected_origin']=origin;part['selected_family']=family;part['selection_fold']=fold;predictions+=part.to_dict('records')
            choices.append(dict(selection_target=target,scope=scope,fold=fold,train_people=train_key,test_people=';'.join(data.ids[i] for i in test),origin=origin,family=family,config=config,
              chosen_inner_macro_f1=best[0],chosen_inner_balanced_accuracy=best[1],chosen_inner_accuracy=best[2],n_families=len(candidates)))
    return predictions,choices

def main():
    p_families=['text','audio','fusion','question_text','question_fusion','question_fusion_activity','question_fusion_temporal5','q_text_length','q_text_length_noanswer','q_text_length_audio','q_tfidf','q_tfidf_audio']
    p_text=['text','question_text','q_text_length','q_text_length_noanswer','q_tfidf']
    numeric=['text','audio','fusion','question_only','question_text','question_audio','question_fusion','question_fusion_activity','question_fusion_temporal5','question_fusion_replace_ratio','question_fusion_raw_onset','question_fusion_raw_audio']
    q_all=[('main',f) for f in numeric]+[('length',f) for f in ['q_text_length','q_text_length_noanswer','q_text_length_audio','q_text_length_audio_activity','q_text_length_noanswer_audio_activity']]+[('sparse',f) for f in ['q_tfidf','q_tfidf_audio']]+[('rvad',f) for f in ['audio_rvad','fusion_rvad','question_audio_rvad','question_fusion_rvad']]+[('ordinal',f) for f in ['question_text','question_fusion','question_fusion_temporal5']]
    q_text=[('main',f) for f in ['text','question_only','question_text']]+[('length',f) for f in ['q_text_length','q_text_length_noanswer']]+[('sparse','q_tfidf'),('ordinal','question_text')]
    rows=[];choices=[]
    for target,candidates in [('participant_text_selection',[('participant',f) for f in p_text]),('participant_all_selection',[('participant',f) for f in p_families]),('answer_text_selection',q_text),('answer_all_selection',q_all)]:
        rr,cc=run(target,candidates);rows+=rr;choices+=cc;print('family selector complete',target,flush=True)
    p=pd.DataFrame(rows);summary=[]
    for key,z in p.groupby(['selection_target','scope']):summary.append(dict(zip(['selection_target','scope'],key),**metric([LABELS.index(x) for x in z.truth],[LABELS.index(x) for x in z.predicted])))
    csv_new('family_selection/predictions.csv',p);csv_new('family_selection/choices.csv',choices);csv_new('family_selection/metrics.csv',summary)
    csv_new('family_selection/frequencies.csv',pd.DataFrame(choices).groupby(['selection_target','scope','origin','family']).size().reset_index(name='n_folds'))
    json_new('family_selection/candidates.json',dict(participant_all=p_families,participant_text=p_text,answer_all=q_all,answer_text=q_text,
      warning='Input family menu was constructed during this exploratory turn. Prior VAD/feature discovery and grading not replayed. This is not a new independent final evaluation.'))
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main()
