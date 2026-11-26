"""Test a common ASR content-onset approximation on all 168 responses, speaker-disjoint."""
from pathlib import Path
import argparse
import json
import re
import unicodedata
import warnings
from scipy.stats import binomtest
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from run import HERE, SOURCE, Data, np, pd, ex, sha, write, measure, patient_aggregate

COLS=['p_low','p_mid','p_high']
LABELS=['低','中','高']
# Defined from the listening instructions, not from model outcomes. These are lexical heuristics,
# not utterance-level semantic annotation. Do not remove a leading lexical “その” or “あの”.
FILLER=re.compile(r'^(?:そうですね|そうですか|うんと|ええっと|ええと|え[ーぇえっ]*と|え[ーぇえ]+|あ[ーぁあ]+|う[ーう]+ん(?:と)?|うん|ん[ーん]+(?:と)?|ま[ーあ]+|はい)')
APOLOGY=r'(?:すみません|すいません|ごめんなさい|申し訳(?:ありません|ないです))'
NONANSWER=re.compile(rf'^(?:{APOLOGY})*(?:(?:ちょっと|よく|全然|あまり|すぐには|今は|今ちょっと){{0,3}}(?:'
                     r'(?:分|わ)か(?:りません|らな(?:い|くて)|んない|りかねます)|知(?:りません|らない)|覚えて(?:いません|いない|ません|ない)|'
                     r'思い出せ(?:ません|ない)|答え(?:られません|られない)|忘れ(?:ました|ています|た)|わからん)'
                     rf'(?:です|ね|よ|けど|かな|と思います|ですね|すみません|ちょっと){{0,4}}(?:{APOLOGY})*)$')


def norm(s):
    return ''.join(x for x in unicodedata.normalize('NFKC',s).lower() if not(x.isspace() or unicodedata.category(x)[0] in 'PS'))


def onset(j):
    chars=[];full=[];invalid=0;duration=j['duration_s']
    for w in j['words']:
        text=norm(w['word']);a=w['start'];b=w['end']
        if not text:continue
        if not(np.isfinite(a) and np.isfinite(b) and 0<=a<=b<=duration+.05):invalid+=1;continue
        chars.extend([(a,b,w['probability'],text)]*len(text));full.append(text)
    z=''.join(full)
    if not z:return dict(asr_first=np.nan,content=np.nan,status='no_word_timing',removed_prefix_chars=0,boundary_word_duration=np.nan,
                         content_word_confidence=np.nan,invalid_words=invalid,prefix_inside_timing_unit=False)
    start=chars[0][0];k=0
    while k<len(z) and (m:=FILLER.match(z[k:])):k+=m.end()
    tail=z[k:]
    # A final trailing filler in an otherwise explicit nonanswer does not convert it to content.
    tail_test=re.sub(r'(?:えーと|えっと|えー|うーん|はい|まあ)$','',tail)
    extra=dict(asr_first=start,removed_prefix_chars=k,invalid_words=invalid,prefix_inside_timing_unit=False)
    def missing(status):return dict(**extra,content=np.nan,status=status,boundary_word_duration=np.nan,content_word_confidence=np.nan)
    if not tail_test or re.fullmatch(APOLOGY,tail_test) or NONANSWER.fullmatch(tail_test):return missing('no_content_by_rule')
    if z[k:].startswith(('すみません','すいません','ごめんなさい')):
        k+=len(next(x for x in ('すみません','すいません','ごめんなさい') if z[k:].startswith(x)))
        while k<len(z) and (m:=FILLER.match(z[k:])):k+=m.end()
    if k>=len(z):return missing('no_content_by_rule')
    a,b,p,_=chars[k];inside=(k>0 and chars[k-1] is chars[k]);extra.update(removed_prefix_chars=k,prefix_inside_timing_unit=inside)
    return dict(**extra,content=a,status='estimated',boundary_word_duration=b-a,content_word_confidence=p)


def manual_audit(out,table):
    mid=HERE/'onset_control_comparison/聴取と自動検出の比較.csv';low=HERE/'low_onset_controls/低の聴取と自動検出の照合.csv'
    a=pd.read_csv(mid).assign(paper_label='中');b=pd.read_csv(low)
    cols=['participant_id','question','paper_label','human_content_lo','human_content_hi']
    checks=pd.concat([a[cols],b[cols]],ignore_index=True).rename(columns={'question':'question_id'}).merge(table,on=['participant_id','question_id'],validate='one_to_one')
    assert len(checks)==13
    checks['human_content_exists']=checks.human_content_lo.notna()
    checks['automatic_content_exists']=checks.content.notna()
    def interval_error(c):
        t=checks[c];lo=checks.human_content_lo;hi=checks.human_content_hi
        return np.maximum.reduce([lo-t,t-hi,np.where(t.notna(),0.,np.nan)])
    for i in ['vad_onset','asr_first','content']:checks[i+'_distance_to_human_interval']=interval_error(i)
    write(out,'聴取13件との照合.csv',checks)
    same=checks[checks.human_content_exists & checks.automatic_content_exists]
    status=dict(hand_checked_recordings=len(checks),human_content_n=int(checks.human_content_exists.sum()),
        matched_content_n=len(same),missed_content_n=int((checks.human_content_exists & ~checks.automatic_content_exists).sum()),
        human_nonanswer_n=int((~checks.human_content_exists).sum()),
        correctly_identified_no_content=int((~checks.human_content_exists & ~checks.automatic_content_exists).sum()),
        comparable_content_vad_interval_median_error=float(same.vad_onset_distance_to_human_interval.median()),
        comparable_content_first_asr_interval_median_error=float(same.asr_first_distance_to_human_interval.median()),
        comparable_content_estimated_interval_median_error=float(same.content_distance_to_human_interval.median()),
        comparable_content_estimated_within_half_second=int(same.content_distance_to_human_interval.le(.5).sum()),
        comparable_content_vad_within_half_second=int(same.vad_onset_distance_to_human_interval.le(.5).sum()),
        audit_not_random='Manually examined pilot answers (q2/q6), not a representative transcription benchmark.')
    (out/'manual_check_summary.json').write_text(json.dumps(status,ensure_ascii=False,indent=2))


def run(out,asr_root):
    asrpath=asr_root/'word_timestamps';protocol_path=asr_root/'asr_protocol.json';protocol=json.loads(protocol_path.read_text())
    assert not protocol['failures'] and protocol['n_records']==168
    out.mkdir(parents=True,exist_ok=True)
    sources=[HERE/'tables/audio_inventory.csv',HERE/'tables/participant_predictions.csv',SOURCE/'energy_cache.npz',SOURCE/'recording_map.csv',
             HERE/'onset_control_comparison/聴取と自動検出の比較.csv',HERE/'low_onset_controls/低の聴取と自動検出の照合.csv',protocol_path]
    hashes={p:sha(p) for p in sources};d=Data();inv=pd.read_csv(sources[0]).set_index('recording');rows=[]
    for i,r in enumerate(d.x.itertuples()):
        j=json.loads((asrpath/f'{r.participant_id}_{r.question_id}.json').read_text());recording=d.map.answer.iloc[i]
        assert j['recording']==recording and j['audio_sha256']==inv.loc[recording,'sha256'] and (j['participant_id'],j['question_id'])==(r.participant_id,r.question_id)
        rows.append(dict(participant_id=r.participant_id,question_id=r.question_id,cohort=r.cohort,vad_onset=d.raw[i,0],
                         timing_source=j.get('timing_source','regenerated_faster_whisper_large_v3'),**onset(j)))
    table=pd.DataFrame(rows);write(out,'全168回答_開始時刻候補.csv',table)
    manual_audit(out,table)
    first=table.asr_first.to_numpy();content=table.content.to_numpy();vad=d.raw[:,0];valid=np.isfinite(content)
    # Deliberate matched-missingness control: the two representation arms use identical rows
    # with observed delays, so any contrast is not caused by dropping/imputing a different set.
    variants={
        'vad_first_relative_existing':(vad,True),
        'vad_first_raw':(vad,False),
        'asr_first_raw':(first,False),
        'vad_first_raw_matched':(np.where(valid,vad,np.nan),False),
        'asr_first_raw_matched':(np.where(valid,first,np.nan),False),
        'content_raw':(content,False),
        'vad_first_relative_matched':(np.where(valid,vad,np.nan),True),
        'content_relative_proxy':(content,True), # methodological sensitivity, mismatched reply vs baseline onset meanings
    }
    original=pd.read_csv(sources[1]);original=original[original.scope.isin(['lopo','old20_new8'])].set_index(['scope','model','participant_id'],verify_integrity=True)
    records=[];folds=[];max_diff=0.
    old_ids=tuple(map(int,d.old));only_old=[(tuple(j for j in old_ids if j!=i),(i,)) for i in old_ids]
    for scope,splits in [('lopo',d.splits('all28')),('old20_new8',d.splits('old20_to_new8')),('old20_lopo',only_old)]:
        for num,(train0,test0) in enumerate(splits,1):
            train=list(train0);test=list(test0);assert not set(train)&set(test);tr=d.rows(train);te=d.rows(test)
            z0=d.features('fusion',tr)
            fits=[('text_reference','text',z0[:,:2])]
            for mode,(on,relative) in variants.items():
                v=on.copy()
                if relative:
                    normal=d.reference[:,0];scale=max(.001,.1*np.median(abs(normal[tr])));v=(v-normal)/(abs(normal)+scale)
                median_by_q=[]
                for q in range(6):
                    ix=tr[(d.slots[tr]==q)&np.isfinite(v[tr])];assert len(ix)>0
                    median_by_q.append(float(np.median(v[ix])))
                v-=np.asarray(median_by_q)[d.slots]
                fitted=make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(v[tr,None]);xx=z0.copy();xx[:,2]=fitted.transform(v[:,None])[:,0]
                if mode.startswith('vad_first_relative_existing'):assert np.allclose(xx,z0,rtol=0,atol=1e-12)
                fits.extend([(mode,'audio',xx[:,2:]),(mode,'fusion',xx)])
                folds.append(dict(scope=scope,fold=num,variant=mode,n_train=len(train),test_people=';'.join(d.ids[i] for i in test),
                                  n_missing_train=int(np.isnan(v[tr]).sum()),n_missing_eval=int(np.isnan(v[te]).sum()),q_train_medians=json.dumps(median_by_q)))
            truth=d.coarse[d.who[tr]];counts=np.bincount(truth,minlength=3)
            for mode,model,x in fits:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always',ConvergenceWarning);m=ex.classifier(.1,None).fit(x[tr],truth,sample_weight=len(truth)/(3*counts[truth]))
                assert not any(issubclass(q.category,ConvergenceWarning) for q in caught)
                ids,pp,_=patient_aggregate(d,te,m.predict_proba(x[te]));assert np.array_equal(m.classes_,[0,1,2])
                for pid,p in zip(ids,pp):
                    name=d.ids[pid]
                    if mode in ('vad_first_relative_existing','text_reference') and scope!='old20_lopo':
                        rr=original.loc[(scope,model,name)];assert rr.pred==p.argmax();max_diff=max(max_diff,float(abs(rr[COLS].to_numpy(float)-p).max()))
                    records.append(dict(scope=scope,fold=num,variant=mode,model=model,participant_id=name,true=d.coarse[pid],pred=int(p.argmax()),**dict(zip(COLS,p))))
            d.fit_cache.clear()
    pred=pd.DataFrame(records);stats=[];paired=[]
    for (scope,model,mode),g in pred.groupby(['scope','model','variant'],sort=False):
        y=g.true.to_numpy();p=g.pred.to_numpy();z=measure(y,p)
        stats.append(dict(scope=scope,model=model,variant=mode,**z,middle_correct=int(((p==1)&(y==1)).sum()),
                          middle_n=int((y==1).sum()),middle_precision=float(((p==1)&(y==1)).sum()/max(1,(p==1).sum()))))
        if model=='text':continue
        arms=['vad_first_relative_existing']
        if mode=='content_raw':arms+=['vad_first_raw','vad_first_raw_matched','asr_first_raw_matched']
        if mode=='content_relative_proxy':arms+=['vad_first_relative_matched']
        for other in arms:
            h=pred[(pred.scope==scope)&(pred.model==model)&(pred.variant==other)].set_index('participant_id').loc[g.participant_id];assert np.array_equal(y,h.true)
            before_correct=y==h.pred.to_numpy();after_correct=p==y;rp=(~before_correct)&after_correct;hm=before_correct&~after_correct
            rescue=int(rp.sum());harm=int(hm.sum())
            paired.append(dict(scope=scope,model=model,variant=mode,reference=other,n=len(y),rescued=rescue,harmed=harm,
                reference_correct=int(before_correct.sum()),variant_correct=int(after_correct.sum()),
                descriptive_exact_mcnemar_p=binomtest(rescue,rescue+harm,.5).pvalue if rescue+harm else 1.,
                rescued_ids=';'.join(g.participant_id[rp]),harmed_ids=';'.join(g.participant_id[hm])))
    refcounts=pred[(pred.variant=='vad_first_relative_existing') & (pred.scope=='old20_lopo')].assign(ok=lambda a:a.true==a.pred).groupby('model').ok.sum().to_dict()
    assert refcounts=={'audio':17,'fusion':17}
    assert max_diff<1e-12 and all(sha(p)==h for p,h in hashes.items())
    write(out,'全体評価.csv',stats);write(out,'同一被験者での改善悪化.csv',paired);write(out,'全被験者の予測.csv',pred);write(out,'学習側前処理の点検.csv',folds)
    meta=dict(n_answers=len(table),status_counts=table.status.value_counts().to_dict(),missing_by_cohort=table.groupby('cohort').content.apply(lambda x:int(x.isna().sum())).to_dict(),
              baseline_reproduced_max_error=max_diff,source_hashes_unchanged=True,no_test_subjects_in_training=True,
              fit_preprocessor_on_training_only=True,middle_and_other_labels='unchanged',
              manual_timing='Audit only, not a replacement in the primary feature calculation.',
              timing_sources=table.timing_source.value_counts().to_dict(),old20_lopo_reference_reproduced=refcounts,
              timing_source_caveat=protocol.get('caveat','Timing regenerated with the same offline recognizer for every file.'),
              first_vs_content='Same algorithm applied to every set of timed words. Content is only a lexical heuristic, not a human annotation; nonanswers/missing are NaN. Raw comparison uses train-only question centers/scaling without dividing by the onset of a different baseline task.')
    (out/'validation.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    print(json.dumps(meta,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'full_content_onset');p.add_argument('--asr-root',type=Path)
    args=p.parse_args();out=args.out.resolve();asr_root=args.asr_root.resolve() if args.asr_root else out
    if out==HERE or not out.is_relative_to(HERE) or (out/'validation.json').exists():p.error('Use an unused analysis directory under diagnosis/')
    run(out,asr_root)
