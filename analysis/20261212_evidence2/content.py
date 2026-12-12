"""Question-specific content features and paired human-transcript substitution."""
import ast, json, re, time, unicodedata
import numpy as np
import pandas as pd
from common import *
import run_audio as old_audio

LEGACY=ROOT/'20260915/run_steps1_to3.py'
QUESTIONS=ROOT/'問題文.txt'
RUBRIC=ROOT/'20260914/synthetic_counterfactual_stage1/question_spec_q1_q6.md'
REFS=ROOT/'20260803/audio_pipeline/step1_outputs_large_v3'
MODEL='intfloat/multilingual-e5-base'

def frozen_rules():
    r={}
    for n in ast.parse(LEGACY.read_text()).body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and getattr(n.targets[0],'id','') in ('REF','CONCEPT'):
            r[n.targets[0].id]=ast.literal_eval(n.value)
    question_lines=[re.sub(r'^\d+問目：','',w.strip()) for w in QUESTIONS.read_text(encoding='utf-8-sig').splitlines() if w.strip()]
    rubric=RUBRIC.read_text()
    rubric_lines=re.findall(r'^### 実際の質問文\s*\n([^\n]+)',rubric,re.M)
    compact=lambda s:re.sub(r'\s+','',s)
    assert len(question_lines)==len(rubric_lines)==6 and list(map(compact,question_lines))==list(map(compact,rubric_lines))
    assert set(r['REF'])==set(r['CONCEPT'])==set(range(1,7))
    inventory=dict(question_spec=str(RUBRIC.relative_to(ROOT)),question_sheet=str(QUESTIONS.relative_to(ROOT)),
                                                reference_dictionary=str(LEGACY.relative_to(ROOT)),matched_old_questions=6,
                                                primary='legacy28 only, 6-question matches from archive',
                                                provisional='all32 assumes new four used old prompts in same order; not verified',
                                                human_reference_home=str(REFS.relative_to(ROOT)),model=MODEL,
                                                keyword_counts={i:len(v) for i,v in r['CONCEPT'].items()},
                                                comments='Legacy q2–q3 specification notes ambiguous or technically imprecise question wording; content benchmark is exploratory.')
    if (T/'content_material_inventory.json').exists():
        assert json.loads((T/'content_material_inventory.json').read_text())==json.loads(json.dumps(inventory))
    else: dump('content_material_inventory.json',inventory)
    return r

def match_transcripts():
    paths,_=old_audio.files()
    d=pd.read_csv(ROOT/'20261028/extended_vad_search/input_snapshot.csv',keep_default_na=False).set_index(['participant_id','question_id'],verify_integrity=True)
    hist=pd.read_csv(ROOT/'20261022/vocabulary_stability_repair/recomputed_text_features_168.csv',keep_default_na=False)
    idmap=json.loads((ROOT/'20261022/onset_fluency_validation/private/id_map.json').read_text())
    hist['participant_id']=hist.participant_id.map(idmap);hist=hist.set_index(['participant_id','question_id'],verify_integrity=True)
    for i,(p,q) in enumerate(D[['participant_id','question_id']].itertuples(index=False,name=None)):
        har=None
        if (p,q) in d.index:
            archived_asr=str(d.loc[(p,q),'transcription']).strip()
            asr=archived_asr
            archived_vocab_text=str(hist.loc[(p,q),'transcription']).strip()
            v=REFS/(paths[p,q].stem+'.word_timestamps.json')
            if v.is_file():
                assert re.search(r'_q?'+q[1:]+r'$',paths[p,q].stem)
                obj=json.loads(v.read_text())
                hh=obj.get('human_reference')
                if isinstance(hh,str) and hh.strip():har=hh.strip()
                if COHORT[i//6]=='old20':
                    assert not archived_asr and isinstance(obj.get('asr_text'),str),(p,q)
                    asr=obj['asr_text'].strip()
            # The old vocabulary calculation intentionally used a manual transcript;
            # do not confuse it with the untouched ASR input in the acoustic-input archive.
            if COHORT[i//6]=='old20': assert har is not None and archived_vocab_text==har,(p,q)
            else: assert archived_vocab_text==asr,(p,q)
        else:
            v=SRC/'private/asr'/f'{p}_{q}.json'
            obj=json.loads(v.read_text())
            assert obj['participant_id']==p and obj['question_id']==q
            asr=''.join(s['text'] for s in obj['segments']).strip()
        yield i,p,q,asr,har

def make_features():
    rules=frozen_rules()
    import torch
    from sentence_transformers import SentenceTransformer
    import importlib.metadata as md
    torch.set_num_threads(8);torch.set_num_interop_threads(1)
    text=list(match_transcripts())
    assert len(text)==192 and all(sum(bool(r[3]) for r in text if COHORT[r[0]//6]==c)>.90*sum(COHORT==c)*6 for c in np.unique(COHORT))
    req=[r[3] for r in text]+[r[4] for r in text if r[4] is not None]
    model=SentenceTransformer(MODEL,local_files_only=True,device='cpu')
    e=model.encode(['query: '+s for s in req],batch_size=16,normalize_embeddings=True,show_progress_bar=False)
    refs=model.encode(['passage: '+rules['REF'][q] for q in range(1,7)],normalize_embeddings=True,show_progress_bar=False)
    ai=0; hi=len(text); rows=[]
    from difflib import SequenceMatcher
    norm=lambda a:unicodedata.normalize('NFKC',a)
    def hit(q,s):
        return float(np.mean([bool(re.search(x,norm(s),re.I)) for x in rules['CONCEPT'][q]]))
    for j,p,q,s,h in text:
        k=int(q[1:]); sim=float(e[ai]@refs[k-1]) if s else np.nan;cv=hit(k,s)
        ai+=1
        hs,hc,match=np.nan,np.nan,np.nan
        if h is not None:
            hs=float(e[hi]@refs[k-1]);hc=hit(k,h); hi+=1
            match=SequenceMatcher(None,norm(s),norm(h),autojunk=False).ratio()
        rows.append(dict(participant_id=p,question_id=q,cohort=COHORT[j//6],
                         reference_similarity=sim,keyword_coverage=cv,has_human=h is not None,asr_chars=len(s),
                         human_similarity=hs,human_coverage=hc,char_similarity=match,
                         exact_text_match=norm(s)==norm(h) if h is not None else None,human_chars=len(h) if h is not None else np.nan))
    assert hi==len(e)==len(req)
    out=pd.DataFrame(rows)
    save('content_features.csv',out)
    dump('embedding_environment.json',dict(model=MODEL,sentence_transformers=md.version('sentence-transformers'),torch=torch.__version__,
                                          dim=refs.shape[1],max_seq_length=int(model.max_seq_length),device='cpu',
                                          revision=getattr(model[0].auto_model.config,'_commit_hash',None),
                                          asr_rows=len(text),human_reference_rows=int(out.has_human.sum()),
                                          human_reference_people=int(out.query('has_human').participant_id.nunique())))
    dump('content_transcript_lineage.json',dict(old20_asr='20260803/audio_pipeline/step1_outputs_large_v3/*.word_timestamps.json: asr_text; same JSON and recording as human_reference',
        added8_asr='20261028/extended_vad_search/input_snapshot.csv: transcription',
        new4_asr='analysis/20261210_lopo32/private/asr/*.json: joined segments',
        archived_vocabulary_old20='recomputed_text_features_168.csv, all 120 text values match archived human references, not the unmodified ASR',
        archived_vocabulary_added8='recomputed_text_features_168.csv, all 48 text values match ASR snapshot',
        variant_5_3='replace only the evaluated person’s newly added content features, leaving archived text difficulty and audio fixed'))

CONT={'similarity':(5,),'keywords':(6,),'content2':(5,6),
      'text2_similarity':(0,1,5),'text2_keywords':(0,1,6),'text2_content2':(0,1,5,6),
      'audio3_similarity':(2,3,4,5),'audio3_keywords':(2,3,4,6),'audio3_content2':(2,3,4,5,6),
      'joint5_content2':(0,1,2,3,4,5,6)}
EXTRA=[('similarity','audio3_similarity'),('keywords','audio3_keywords'),('content2','audio3_content2'),
       ('text2_content2','joint5_content2'),('audio3','audio3_content2'),('joint5','joint5_content2')]

def content_models():
    z=read('content_features.csv')
    assert list(z.participant_id)==list(D.participant_id) and list(z.question_id)==list(D.question_id)
    more=z[['reference_similarity','keyword_coverage']].to_numpy()
    all_rows=[]; all_tests=[]; stats=[]; private=[]
    for scope,size in [('legacy28_confirmed',28),('all32_assumed_numbers',32)]:
        rows=[]
        for i in range(size):
            tr=np.arange(size);tr=tr[tr!=i]
            x=xmat(tr,extra=more)
            for m,cols in {**COL,**CONT}.items():
                p,*_=eval_fold(x,tr,i,cols)
                rows.append(rec(m,i,p,scope=scope))
                if scope=='legacy28_confirmed' and m in CONT and z.iloc[i*6:i*6+6].has_human.any():
                    old=z.iloc[i*6:i*6+6]; qx=x[i*6:i*6+6].copy(); f=old.has_human.to_numpy()
                    qx[f,5:7]=old.loc[old.has_human,['human_similarity','human_coverage']]
                    nu,*_=eval_fold(x,tr,i,cols,heldout_raw=qx)
                    private.append(rec(m,i,nu,asr_pred=int(p.argmax()),n_human=int(f.sum()),**{f'asr_{k}':v for k,v in zip(PROB,p)}))
        df=pd.DataFrame(rows)
        archives=pd.read_csv(SRC/'results/participant_probabilities.csv')
        kind='legacy28' if size==28 else 'fixed32'
        archives=archives.query('scope==@kind')
        for m,nom in [('text2','text'),('audio3','audio'),('joint5','early')]:
            p0=aligned(df,m); p1=archives[archives['mode']==nom].sort_values('participant_id')
            assert p0.participant_id.tolist()==p1.participant_id.tolist()
            np.testing.assert_allclose(p0[PROB],p1[PROB],atol=1e-10,rtol=0)
        stats.extend(dict(scope=scope,**result(m,h)) for m,h in df.groupby('model',sort=False))
        tests=[(scope,'text2',m) for m in CONT]+[(scope,r,m) for r,m in EXTRA]
        all_tests.append(paired_many(df,tests,SEED+51+(size-28)))
        all_rows.append(df)
    save('content_model_predictions.csv',pd.concat(all_rows));save('content_model_metrics.csv',stats);save('content_model_paired.csv',pd.concat(all_tests))
    h=pd.DataFrame(private);save('human_substitution_predictions.csv',h)
    rows=[]
    for m,h0 in h.groupby('model',sort=False):
        n=len(h0); boot=np.random.default_rng(SEED+57).integers(n,size=(10000,n))
        rows.append(dict(model=m,changed=int(sum(h0.asr_pred!=h0.pred)),n_human_answers=h0.n_human.sum(),
                         **paired(h0.asr_pred.to_numpy(),h0.pred.to_numpy(),h0.truth.to_numpy(),boot)))
    df=pd.DataFrame(rows);df['q']=bh(df.p);save('human_substitution_performance.csv',df)
    d=z[z.has_human].copy()
    for out,base,ref in [('similarity_diff','reference_similarity','human_similarity'),('coverage_diff','keyword_coverage','human_coverage')]: d[out]=d[ref]-d[base]
    save('human_substitution_features.csv',d)
    f=[]
    for k in ('similarity_diff','coverage_diff'):
        a=d.groupby('participant_id')[k].mean().dropna().to_numpy(); n=len(a)
        assert n>1
        rg=np.random.default_rng(SEED+58)
        lo,hi=pc_interval(a[rg.integers(n,size=(10000,n))].mean(1))
        p=rand_p((a*rg.choice([-1,1],size=(10000,n))).mean(1),a.mean())
        f.append(dict(feature=k,n=n,n_answers=len(d),mean_delta=a.mean(),mean_abs_answer_delta=d[k].abs().mean(),ci_low=lo,ci_high=hi,p=p))
    k=pd.DataFrame(f);k['q']=bh(k.p);save('human_feature_paired.csv',k)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['extract','fit','all']);a=p.parse_args()
    require();now=time.monotonic()
    if a.stage in ['extract','all']:make_features()
    if a.stage in ['fit','all']:content_models()
    print('content seconds',round(time.monotonic()-now,3),flush=True)
