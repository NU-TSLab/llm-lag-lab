"""Check saved result structure, complete permutations, guarded original sources, and references."""
from common import *
import ast

def main():
    checks=[]
    def check(name,condition,detail=''):
        assert bool(condition),(name,detail);checks.append(dict(check=name,passed=True,detail=str(detail)))
    specifications=[
      ('main/answer_predictions.csv',['scope','stage','family','participant_id','question_id']),
      ('participant/predictions.csv',['scope','stage','family','participant_id']),
      ('text_length/predictions.csv',['scope','stage','family','participant_id','question_id']),
      ('text_control/predictions.csv',['scope','stage','family','participant_id','question_id']),
      ('detector/predictions.csv',['scope','stage','family','participant_id','question_id']),
      ('ordinal/predictions.csv',['scope','stage','family','participant_id','question_id']),
      ('sensitivity/label_predictions.csv',['profile','scope','stage','family','participant_id','question_id']),
      ('question_exclusion/predictions.csv',['question_subset','scope','stage','family','participant_id','question_id']),
      ('nonanswer_subset/predictions.csv',['scope','stage','family','participant_id','question_id']),
      ('no_qid_activity/predictions.csv',['target','scope','stage','family','participant_id','question_id']),
      ('score_regression/predictions.csv',['scope','stage','family','participant_id']),
      ('training_resample/participant_predictions.csv',['iteration','family','participant_id']),
      ('cohort/predictions.csv',['family','participant_id']),
      ('matched_training/predictions.csv',['repeat','family','test_group','participant_id','question_id'])]
    for name,keys in specifications:
        f=pd.read_csv(OUT/name);check('prediction_units_unique:'+name,not f.duplicated(keys).any(),len(f))
        for probability in ['p_low','p_mid','p_high']:
            if probability in f:check('probability_range:'+name+':'+probability,f[probability].between(0,1).all())
        if all(c in f for c in ['p_low','p_mid','p_high']):check('probabilities_sum1:'+name,np.allclose(f[['p_low','p_mid','p_high']].sum(1),1,atol=1e-8))
    f=pd.read_csv(OUT/'family_selection/predictions.csv');check('family_selector_units_unique',not f.duplicated(['selection_target','scope','participant_id','question_id']).any())
    for name in ['main/selected_configs.csv','participant/choices.csv','family_selection/choices.csv','repeated_cv/choices.csv','score_regression/choices.csv']:
        f=pd.read_csv(OUT/name)
        check('all_saved_group_splits_disjoint:'+name,all(not(set(str(t).split(';'))&set(str(e).split(';'))) for t,e in zip(f.train_people,f.test_people)),len(f))
    for name in ['nested_null','participant_null']:
        summary=json.loads((OUT/name/'summary.json').read_text());files=sorted((OUT/name/'replicates').glob('perm_*.json'));check(name+':complete_count',len(files)==summary['completed'],len(files))
        records=[json.loads(p.read_text()) for p in files];iterations=[int(r.get('iteration',i+1)) for i,r in enumerate(records)]
        check(name+':sequential_replicates',iterations==list(range(1,len(files)+1)))
        check(name+':model_fit_counts',all(r['fits']==6104 for r in records))
    blank=pd.read_csv(OUT/'review_packet/人間確認_記入欄.csv');check('human_review_not_fabricated',len(blank)==28 and blank.human_label.isna().all())
    q=pd.read_csv(OUT/'raw_quality/recordings.csv');check('all196_raw_audio_checked',len(q)==196 and q.recording.nunique()==196)
    original=pd.read_csv(SOURCE/'protected_input_hashes.csv');check('all379_originals_unchanged',all(sha(r.path)==r.sha256 for r in original.itertuples()),len(original))
    for path in Path(__file__).resolve().parent.glob('*.py'):ast.parse(path.read_text(),filename=str(path))
    check('all_current_scripts_parse',True)
    csv_new('verification/final_structure_checks.csv',checks);json_new('verification/final_structure.json',dict(n_checks=len(checks),all_passed=True,
      warning='Structural, probability, split and source checks do not remove historical model-selection bias or establish causal knowledge measurement.'))
    print('Final structural checks passed',len(checks),flush=True)
if __name__=='__main__':main()
