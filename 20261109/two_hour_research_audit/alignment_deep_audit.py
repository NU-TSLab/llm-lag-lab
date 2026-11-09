"""Investigate the added-cohort written/oral mismatch before attributing model errors to audio."""
from common import *
from scipy.stats import spearmanr

def rho(x,y):return float(spearmanr(x,y).statistic) if len(set(x))>1 and len(set(y))>1 else np.nan

def main():
    d=Data();profiles=pd.read_csv(OUT/'labels/profiles.csv');ids=json.loads((ROOT/'20261022/onset_fluency_validation/private/id_map.json').read_text());reverse={v:k for k,v in ids.items()}
    mapping=pd.read_csv(ROOT/'20261028/extended_vad_search/recording_map.csv');audio=pd.read_csv(ROOT/'20261028/extended_vad_search/source_hashes_private.csv').set_index('recording');checks=[]
    for i,row in d.frame.iterrows():
        pid=row.participant_id;q=row.question_id;raw=reverse[pid];snapshot=d.g['d'].iloc[i];expected=f'{raw}_{q}'
        ap=Path(audio.loc[mapping.answer.iloc[i],'path']);npth=Path(audio.loc[mapping.baseline.iloc[i],'path'])
        tp=ROOT/'20261019/comprehension_models/transcriptions/session1/text'/f'{expected}.txt'
        if not tp.exists():tp=ROOT/'audio_inputs'/f'{expected}.txt'
        checks.append(dict(participant_id=pid,question_id=q,response_id_matches=snapshot.response_id==expected,audio_filename_matches=ap.stem==expected,
          baseline_filename_matches=npth.stem==f'{raw}_normal',transcript_hash_matches=sha(tp)==row.transcript_sha256,transcript_text_matches=tp.read_text(encoding='utf-8-sig').strip()==row.transcript_original))
    check=pd.DataFrame(checks)
    rawcheck=OUT/'target_alignment/id_filename_checks.csv'
    if rawcheck.exists():
        assert pd.read_csv(rawcheck).equals(check),'Initial filename audit changed unexpectedly'
    else:csv_new('target_alignment/id_filename_checks.csv',check)
    # Missing response_id in the added cohort and one pre-existing "noraml" filename are
    # naming conventions, not a discovered person mismatch. Preserve them, do not repair sources.
    normalized=[]
    for i,row in d.frame.iterrows():
        raw=reverse[row.participant_id];snapshot=d.g['d'].iloc[i];npth=Path(audio.loc[mapping.baseline.iloc[i],'path'])
        normalized.append(dict(participant_id=row.participant_id,question_id=row.question_id,
          response_id_missing=bool(pd.isna(snapshot.response_id)),response_id_compatible=bool(pd.isna(snapshot.response_id) or snapshot.response_id==f'{raw}_{row.question_id}'),
          baseline_existing_typo_alias=bool(npth.stem==f'{raw}_noraml'),baseline_participant_compatible=bool(npth.stem in [f'{raw}_normal',f'{raw}_noraml']),
          audio_filename_matches=bool(check.audio_filename_matches.iloc[i]),transcript_hash_matches=bool(check.transcript_hash_matches.iloc[i]),transcript_text_matches=bool(check.transcript_text_matches.iloc[i])))
    norm=pd.DataFrame(normalized);required=['response_id_compatible','baseline_participant_compatible','audio_filename_matches','transcript_hash_matches','transcript_text_matches']
    assert norm[required].all().all(),norm.loc[~norm[required].all(axis=1)]
    csv_new('target_alignment/id_filename_normalized_checks.csv',norm)
    spec=importlib.util.spec_from_file_location('readonly_paper_deep_alignment',ROOT/'20261023/oral_answer_paper_proxy/evaluate.py');paper=importlib.util.module_from_spec(spec);spec.loader.exec_module(paper);records,discrepancies=paper.load_paper()
    data={r['participant_id']:r for r in records};official=pd.read_csv(OUT/'score_regression/official_scores.csv').set_index('participant_id');rows=[];sens=[];loo=[]
    for profile in ['primary','technical_strict','core_tolerant','prior_ai']:
        per=[]
        for pid,z in profiles.groupby('participant_id'):
            series=z.set_index('question_id')[profile];numeric={int(q[1:]):LABELS.index(v) for q,v in series.items()};items=data[pid]['items']
            direct=[q for q,details in paper.QUESTION_ITEMS.items() if details['direct']]
            equal_question_mean=np.mean([np.mean([items[j] for j in paper.QUESTION_ITEMS[q]['direct']]) for q in direct])
            union=sorted(set(j for q in direct for j in paper.QUESTION_ITEMS[q]['direct']));union_mean=np.mean([items[j] for j in union])
            per.append(dict(participant_id=pid,cohort=official.loc[pid].cohort,profile=profile,content_mean=np.mean(list(numeric.values())),content_mean_direct=np.mean([numeric[q] for q in direct]),
                paper_score=data[pid]['paper_score'],paper_direct_equal_question=equal_question_mean,paper_direct_items_fraction=union_mean,
                **{f'paper_q{q}_direct_fraction':np.mean([items[j] for j in paper.QUESTION_ITEMS[q]['direct']]) for q in direct},
                **{f'content_q{q}':numeric[q] for q in range(1,7)}))
        frame=pd.DataFrame(per);rows+=per
        for scope,z in [('all28',frame),('old20',frame[frame.cohort=='old20']),('new8',frame[frame.cohort=='new8'])]:
            for x,y in [('paper_score','content_mean'),('paper_direct_equal_question','content_mean_direct'),('paper_direct_items_fraction','content_mean_direct')]:
                sens.append(dict(profile=profile,scope=scope,left=x,right=y,n_people=len(z),rho=rho(z[x],z[y])))
        new=frame[frame.cohort=='new8']
        for pid in new.participant_id:
            z=new[new.participant_id!=pid];loo.append(dict(profile=profile,excluded=pid,n_people=7,rho=rho(z.paper_score,z.content_mean)))
    csv_new('target_alignment/profile_and_direct_item_correlations.csv',sens);csv_new('target_alignment/participant_target_profiles.csv',rows);csv_new('target_alignment/new8_leave_one_out_correlations.csv',loo)
    # Do the predictions align with the paper target or with the independent oral-content diagnostic?
    prediction=pd.read_csv(OUT/'participant/predictions.csv');new=prediction[(prediction.scope=='old20_to_new8')&(prediction.stage=='fixed')]
    content=pd.DataFrame(rows);content=content[content.profile=='primary'].set_index('participant_id');assoc=[]
    for family,z in new.groupby('family'):
        expectation=z.p_mid+2*z.p_high;oral=z.participant_id.map(content.content_mean);written=z.participant_id.map(content.paper_score)
        assoc.append(dict(family=family,n_people=len(z),expected_class_vs_content_mean_rho=rho(expectation,oral),expected_class_vs_paper_score_rho=rho(expectation,written)))
    csv_new('target_alignment/predicted_class_target_correlations.csv',assoc)
    json_new('target_alignment/deep_validation.json',dict(n_answer_rows=168,all_available_response_audio_baseline_transcript_identifiers_compatible=True,missing_response_id_rows=int(norm.response_id_missing.sum()),baseline_typo_alias_rows=int(norm.baseline_existing_typo_alias.sum()),official_workbook_rows_validated=True,score_discrepancies=discrepancies,
       cannot_verify=['Whether the speaker at recording time really corresponds to the filename.','Whether an ASR error changes the content grade.','Independent blinded human agreement on oral grades.'],
       caution='Correlations on 8 already inspected participants are exploratory. Disagreement does not establish which target is correct.'))
    print(pd.DataFrame(sens).query("scope=='new8'").to_string(index=False));print(pd.DataFrame(assoc)[['family','expected_class_vs_content_mean_rho','expected_class_vs_paper_score_rho']].to_string(index=False))
if __name__=='__main__':main()
