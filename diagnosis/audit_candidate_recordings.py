"""Read-only linkage, grade, signal, and transcript cross-check of exclusion candidates."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import unicodedata

import soundfile as sf
from run import Data, HERE, ROOT, SOURCE, np, pd, sha, write

DEST=HERE/'candidate_data_quality_recheck'
MID=HERE/'middle_error_cases'
INV=HERE/'tables/audio_inventory.csv'
ASR=HERE/'full_content_onset/word_timestamps'
ASR_OLD=DEST/'private_regenerated_asr'
LABELS=ROOT/'20261109/answer_label_independent_trial/outputs/run_ucqyxsb4/回答ラベル_ファイル名対応付き.csv'
PAPER=ROOT/'20261023/oral_answer_paper_proxy/evaluate.py'
SOURCE_GRADES=ROOT/'テスト採点.xlsx'
OLDER_LABELS=ROOT/'20261023/oral_answer_content_audit/content_ratings_168.csv'
TOPIC_LABELS='低中高'


def compact(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s) if c.isalnum()).lower()


def distance(a,b):
    prev=list(range(len(b)+1))
    for i,c in enumerate(a,1):
        new=[i]
        for j,x in enumerate(b,1):
            new.append(min(new[-1]+1,prev[j]+1,prev[j-1]+int(c!=x)))
        prev=new
    return prev[-1]


def original_grading():
    spec=importlib.util.spec_from_file_location('quality_paper_raw', PAPER)
    p=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    records, discrepancies = p.load_paper()
    return {r['participant_id']:r for r in records}, discrepancies


def main(allow_partial=False):
    if any(DEST.glob('データ品質_*')):
        raise FileExistsError('Will not overwrite prior quality checks.')
    DEST.mkdir(exist_ok=True)
    d=Data()
    ids=pd.read_csv(MID/'対象者一覧.csv')['被験者ID'].tolist()
    assert len(ids)==5 and all(d.coarse[d.ids.index(i)]==1 for i in ids)
    alias={v:k for k,v in json.loads((ROOT/'20261022/onset_fluency_validation/private/id_map.json').read_text()).items()}
    snap=pd.read_csv(SOURCE/'input_snapshot.csv').set_index(['participant_id','question_id'],verify_integrity=True)
    inv=pd.read_csv(INV,keep_default_na=False).set_index('recording',verify_integrity=True)
    originals=pd.read_csv(SOURCE/'source_hashes_private.csv').set_index('recording',verify_integrity=True)
    new_text=ROOT/'20261019/comprehension_models/transcriptions/session1'
    manifests=pd.read_csv(new_text/'transcriptions.csv').set_index(['participant_id','question_id'],verify_integrity=True)
    known=pd.read_csv(LABELS).set_index(['participant_id','question_id'],verify_integrity=True)
    known_old=pd.read_csv(OLDER_LABELS).set_index(['participant_id','question_id'],verify_integrity=True)
    scores=pd.read_csv(ROOT/'20261112/repeated_holdout22_6/people.csv').set_index('participant_id',verify_integrity=True)
    old_items=pd.read_csv(ROOT/'20261112/item_difficulty_weighting/正誤行列_匿名.csv').set_index('participant_id')
    checks=[]; all_hashes={}
    for ix,r in inv.iterrows():
        p=(ROOT/r.file).resolve(strict=True);assert p.is_relative_to(ROOT)
        h=sha(p);all_hashes[ix]=h
        assert p==Path(originals.loc[ix,'path']).resolve()
        if r.participant_id not in ids: continue
        media,sr=sf.read(p,always_2d=True,dtype='float32')
        blank=not np.any(media)
        active_last_100ms=(np.abs(media[-int(sr/10):])>=.005).any()
        stem=(f'{alias[r.participant_id]}_{r.question_id}' if r.kind=='answer' else f'{alias[r.participant_id]}_normal')
        verify_copy=MID/r.participant_id/('回答音声' if r.kind=='answer' else '基準音声')/(f'{r.participant_id}_{r.question_id or "baseline"}.wav')
        checks.append(dict(recording=ix,participant_id=r.participant_id,question_id=r.question_id or '基準',
                           kind=r.kind,hash_same_as_original=h==originals.loc[ix,'sha256']==r.sha256,
                           copy_matches_original=sha(verify_copy)==h,raw_filename_join_correct=p.stem==stem,
                           frames=len(media),sample_rate=sr,channels=media.shape[1],duration_s=len(media)/sr,
                           exact_silence=blank,clip_fraction_ge_0999=float(np.mean(np.abs(media)>=.999)),
                           peak_dbfs=float(20*np.log10(max(abs(media).max(),1e-10))),
                           rms_dbfs=float(20*np.log10(max(np.sqrt(np.mean(media**2)),1e-10))),
                           vad_active_s=r.vad_active_s,level_contrast_db=r.level_contrast_db,
                           active_sample_last_100ms=bool(active_last_100ms)))
    assert len(inv)==196 and len(checks)==35 and Counter(z['kind'] for z in checks)=={'answer':30,'baseline':5}
    repeated=Counter(all_hashes.values())
    near=pd.read_csv(HERE/'tables/duplicate_near_screen.csv')
    near_real=near[~near.synthetic_control]; a_ids={z['recording'] for z in checks}
    near_candidates=near_real[near_real.a.isin(a_ids)|near_real.b.isin(a_ids)]
    grade_hash=sha(SOURCE_GRADES)
    records,discrepancies=original_grading()
    grade=[]
    for pid in d.ids:
        rec=records[pid]
        items=np.array(list(rec['items'].values()))
        assert np.array_equal(items,old_items.loc[pid].to_numpy())
        truth=TOPIC_LABELS[np.searchsorted([36,56],rec['paper_score'],side='right')]
        committed=scores.loc[pid]
        grade.append(dict(participant_id=pid,is_candidate=pid in ids,raw_workbook_correct_items=int(items.sum()),
                          raw_workbook_score=rec['paper_score'],model_score=committed.score,
                          paper_label=truth,model_label=committed.truth,
                          agrees=bool(rec['paper_score']==committed.score and truth==committed.truth)))
    assert sha(SOURCE_GRADES)==grade_hash

    text=[]; missing=[]
    for a in d.map[d.map.participant_id.isin(ids)].itertuples():
        key=(a.participant_id,a.question_id)
        raw=alias[a.participant_id]; r=inv.loc[a.answer]; base=inv.loc[a.baseline]
        p=ROOT/r.file; pair=snap.loc[key]; ar=known.loc[key]; old=known_old.loc[key]
        assert (base.participant_id,r.participant_id,r.question_id)==(key[0],*key)
        assert ar.answer_audio_filename==p.name and raw==ar.original_participant_id
        if r.cohort=='old20':
            txt_file=p.with_suffix('.txt'); path_consistent=txt_file.is_file()
            ASR_file=ASR_OLD/(f'{key[0]}_{key[1]}.json')
            embedded_sha_matches=None
        else:
            txt_file=new_text/'text'/f'{p.stem}.txt'
            path_consistent=Path(pair.answer_audio).resolve()==p.resolve() and Path(pair.normal_audio).resolve()==(ROOT/base.file).resolve()
            ASR_file=ASR/(f'{key[0]}_{key[1]}.json')
            embedded_sha_matches=(manifests.loc[(raw,a.question_id),'audio_sha256']==all_hashes[a.answer]
                                  if (raw,a.question_id) in manifests.index else None)
        raw_txt=txt_file.read_text(encoding='utf-8-sig').strip()
        assert compact(raw_txt)==compact(ar.transcript_original)
        if r.cohort=='new8':
            assert compact(pair.transcription)==compact(raw_txt)
        copy=(MID/key[0]/'文字起こし'/f'{key[0]}_{key[1]}.txt').read_text().strip()
        asr_txt=''; gap=None; word_near_end=None; final_word_end=None
        if ASR_file.is_file():
            asr=json.loads(ASR_file.read_text())
            assert (asr['participant_id'],asr['question_id'],asr['audio_sha256'])==(*key,all_hashes[a.answer])
            asr_txt=asr['text']
            z,zz=compact(raw_txt),compact(asr_txt)
            gap=distance(z,zz)/max(1,len(z),len(zz))
            ends=[w['end'] for w in asr.get('words',[]) if w.get('end') is not None]
            if ends:
                final_word_end=max(ends)
                word_near_end=abs(r.duration_s-final_word_end)<.20
        else:
            missing.append('_'.join(key))
        text.append(dict(participant_id=key[0],question_id=key[1],cohort=r.cohort,link_ok=path_consistent,
                         source_text_nonempty=bool(compact(raw_txt)),copied_text_exact=copy==raw_txt,
                         source_matches_previous_transcript_hash=hashlib.sha256(raw_txt.encode()).hexdigest()==ar.transcript_sha256,
                         original_ASR_audio_hash_matches=embedded_sha_matches,second_local_asr_done=ASR_file.is_file(),
                         original_chars=len(compact(raw_txt)),second_asr_chars=len(compact(asr_txt)),
                         normalized_character_distance=gap,second_asr_final_word_end_s=final_word_end,
                         end_of_audio_within_0p2_of_last_word=word_near_end,
                         ai_rubric_1023=old.content_label,ai_rubric_1109=ar.answer_label,
                         grading_agrees=old.content_label==ar.answer_label,prior_review_required=ar.review_required))
    if missing and not allow_partial:
        raise RuntimeError('Second local ASR incomplete: '+', '.join(missing))
    assert len(text)==30
    source_score_gaps=pd.DataFrame(discrepancies)
    data_check=pd.DataFrame(checks); text_check=pd.DataFrame(text)
    write(DEST,'データ品質_録音35件.csv',checks)
    write(DEST,'データ品質_筆記28名.csv',grade)
    write(DEST,'データ品質_文字起こし30件.csv',text)
    write(DEST,'データ品質_旧得点CSVとの差.csv',source_score_gaps)
    meta=dict(n_recordings_total=len(inv),candidate_answer_audio=30,candidate_baseline_audio=5,
              all_original_hashes_match_existing=int(sum(h==originals.loc[ix,'sha256'] for ix,h in all_hashes.items())),
              n_byte_identical_recording_pairs=sum(v*(v-1)//2 for v in repeated.values()),
              archived_near_candidate_pairs=len(near_candidates),archived_near_flagged=int(near_candidates.flag.sum()),
              n_digital_silent=int(data_check.exact_silence.sum()),n_recording_with_0999_samples=int(data_check.clip_fraction_ge_0999.gt(0).sum()),
              n_transcript_nonempty=int(text_check.source_text_nonempty.sum()),n_transcript_link_ok=int(text_check.link_ok.sum()),
              new_cohort_original_asr_manifest_rows=int(text_check[text_check.cohort.eq('new8')].original_ASR_audio_hash_matches.notna().sum()),
              new_cohort_original_asr_manifest_audio_hash_matches=int(text_check[text_check.cohort.eq('new8')].original_ASR_audio_hash_matches.eq(True).sum()),
              n_local_ASR_done=int(text_check.second_local_asr_done.sum()),n_distance_at_least_30pct=int(text_check.normalized_character_distance.ge(.3).sum()),
              n_prior_grading_disagreements=int((~text_check.grading_agrees).sum()),n_missing_second_asr=missing,
              official_score_and_label_agree=int(sum(r['agrees'] for r in grade)),
              source_legacy_score_differences=len(discrepancies),
              paper_limit='Scoring spreadsheet, not individual marked paper sheets or independent physical id verification',
              asr_limit='Character differences are screening only; this is not a blinded human audit or proof that recorded sentences are intact')
    (DEST/'データ品質_検証.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    print(json.dumps(meta,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--allow-partial-asr',action='store_true')
    main(p.parse_args().allow_partial_asr)
