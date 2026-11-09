"""Link the report's principal numerical statements to saved result rows."""
from common import *

def main():
    claims=[]
    def exact(file,filters,column,expected,name):
        f=pd.read_csv(OUT/file)
        for key,value in filters.items():f=f[f[key]==value]
        assert len(f)==1,(name,len(f));actual=f.iloc[0][column]
        assert np.isclose(float(actual),float(expected),atol=5e-4,rtol=0),(name,actual,expected)
        claims.append(dict(claim=name,source=file,filters=json.dumps(filters,ensure_ascii=False),column=column,expected=expected,actual=actual,passed=True))
    for scope,counts in [('old20_LOPO',[9,17,17]),('all28_LOPO',[14,22,23]),('old20_to_new8',[6,3,4])]:
        for family,count in zip(['text','audio','fusion'],counts):exact('participant/metrics.csv',dict(scope=scope,stage='fixed',family=family),'correct',count,f'P_{scope}_{family}')
    for scope,counts in [('all28_LOPO',[108,105,116,109]),('old20_to_new8',[34,26,30,35])]:
        for family,count in zip(['question_text','question_fusion','question_fusion_activity','question_fusion_temporal5'],counts):exact('main/metrics.csv',dict(scope=scope,stage='nested',family=family),'correct',count,f'Q_{scope}_{family}')
    for file,families,counts in [('text_length/metrics.csv',['q_text_length','q_text_length_audio','q_text_length_audio_activity','q_text_length_noanswer'],[111,106,110,113]),('text_control/metrics.csv',['q_tfidf','q_tfidf_audio'],[108,103])]:
        for family,count in zip(families,counts):exact(file,dict(scope='all28_LOPO',stage='nested',family=family),'correct',count,'Q_control_'+family)
    for target,counts in [('participant_text_selection',[13,16,5]),('participant_all_selection',[14,22,3]),('answer_text_selection',[78,113,35]),('answer_all_selection',[77,114,35])]:
        for scope,count in zip(['old20_LOPO','all28_LOPO','old20_to_new8'],counts):exact('family_selection/metrics.csv',dict(selection_target=target,scope=scope),'correct',count,target+'_'+scope)
    for profile,scope,counts in [
      ('technical_strict','all28_LOPO',[107,114,109]),('technical_strict','old20_to_new8',[30,29,34]),
      ('core_tolerant','all28_LOPO',[105,101,103]),('core_tolerant','old20_to_new8',[32,30,29]),
      ('prior_ai','all28_LOPO',[109,112,118]),('prior_ai','old20_to_new8',[34,34,33])]:
        for family,count in zip(['question_text','question_fusion','question_fusion_activity'],counts):exact('sensitivity/label_metrics.csv',dict(profile=profile,scope=scope,stage='nested',family=family),'correct',count,'label_'+profile+'_'+scope+'_'+family)
    for target,counts in [('participant',[.722,.432]),('answer',[.831,.582])]:
        families=['fusion','fusion_activity'] if target=='participant' else ['question_fusion','question_fusion_temporal5']
        for family,value in zip(families,counts):exact('training_resample/summary.csv',dict(target=target,family=family),'fraction_less_accurate',value,'training_'+target+'_'+family)
    for scope,family,value in [('all28_LOPO','text',13.159566),('all28_LOPO','fusion',10.088532),('old20_to_new8','text',8.020295),('old20_to_new8','fusion',10.863043),('old20_to_new8','audio_activity',7.216359)]:exact('score_regression/metrics.csv',dict(scope=scope,stage='nested',family=family),'mae_points',value,'score_'+scope+'_'+family)
    for profile,scope,value in [('primary','old20_full',.518072),('primary','old20_score_range_matched',-.089862),('primary','new8',-.824393)]:exact('target_alignment/range_matched_correlations.csv',dict(profile=profile,scope=scope),'rho',value,'alignment_'+scope)
    for scope,value in [('old20',.837900),('new8',-.200321),('old20_score_range_matched',-.007659)]:exact('paper_reliability/summary.csv',dict(scope=scope),'alpha',value,'paper_alpha_'+scope)
    csv_new('verification/report_claims.csv',claims);json_new('verification/report_claims_validation.json',dict(n_claims=len(claims),all_passed=True,
      limitation='Principal saved-row numerical checks, not independent human validation or a proof of all causal interpretations.'))
    print('Principal report numerical claims verified',len(claims),flush=True)
if __name__=='__main__':main()
