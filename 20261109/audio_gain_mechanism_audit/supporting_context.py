"""Attach existing raw measurement and transcript evidence without changing labels."""
from pathlib import Path
import json,hashlib
import pandas as pd
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
F=['response_onset_latency_seconds','continuous_speech_mean_seconds','internal_speech_ratio']
def main():
    ans=pd.read_csv(OUT/'answer_logit_and_weights.csv')
    fr=pd.read_csv(ROOT/'20261109/fixed_vad_classification_comparison/recording_features.csv')
    fr=fr[fr.condition=='energy_current']
    raw=fr[fr.kind=='answer'][['participant_id','question_id']+F+['detected_activity_seconds','duration_seconds','grouping_count']].rename(columns={f:'raw_'+f for f in F})
    normal=fr[fr.kind=='baseline'][['participant_id']+F].rename(columns={f:'baseline_'+f for f in F})
    ans=ans.merge(raw,on=['participant_id','question_id'],validate='many_to_one').merge(normal,on='participant_id',validate='many_to_one')
    ans.to_csv(OUT/'answer_explanations_with_raw_context.csv',index=False,encoding='utf-8-sig')
    co=pd.read_csv(OUT/'fold_fusion_coefficients.csv');rows=[]
    for ev,g in co.groupby('evaluation'):
        for feature in F:
            w=g.pivot(index='fold',columns='class_label',values=feature)
            for target,reference in [('高','低'),('中','低')]:
                d=w[target]-w[reference]
                rows.append(dict(evaluation=ev,feature=feature,target_class=target,reference_class=reference,n_models=len(d),
                    median_coefficient_contrast=float(d.median()),minimum=float(d.min()),maximum=float(d.max()),positive_models=int((d>0).sum()),negative_models=int((d<0).sum())))
    pd.DataFrame(rows).to_csv(OUT/'coefficient_contrasts.csv',index=False,encoding='utf-8-sig')
    ids=json.loads((ROOT/'20261022/onset_fluency_validation/private/id_map.json').read_text());reverse={v:k for k,v in ids.items()}
    quotes=[]
    for pid,questions in [('P012',['q2','q3','q5'])]:
        for q in questions:
            p=ROOT/'20261019/comprehension_models/transcriptions/session1/text'/f'{reverse[pid]}_{q}.txt'
            text=p.read_text(encoding='utf-8-sig').strip()
            quotes.append(dict(participant_id=pid,question_id=q,existing_transcript=text,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                verification='Existing transcript read directly. No new full-audio listening verification or semantic relabeling.'))
    pd.DataFrame(quotes).to_csv(OUT/'verified_transcript_context.csv',index=False,encoding='utf-8-sig')
    print('Raw answer/baseline contexts, coefficient contrasts, three transcript checks saved.')
if __name__=='__main__':main()
