from pathlib import Path
import sys,os,json,importlib.util,functools,hashlib,re,sqlite3,platform
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch,spacy
from audit_db import connect,rows
from scorer import StableScorer,candidates,normalize
torch.manual_seed(20261022);np.random.seed(20261022)
from embedding_utils import PlamoEmbedder
nlp=spacy.load('ja_ginza');emb=PlamoEmbedder();emb.model.eval()
encode=functools.lru_cache(maxsize=None)(emb.encode)
scorer=StableScorer(nlp,encode)
old=pd.read_csv(ROOT/'20260810/best_model_predictions_all_120_answers.csv')
old=old.rename(columns={'corrected_transcription':'transcription'});old['question_id']='q'+old.question_no.astype(str);old['cohort']='旧20名'
new=pd.read_csv(ROOT/'20261022/text_audio_comparison/input_features_48.csv');new['cohort']='新8名'
df=pd.concat([old,new],ignore_index=True)[['participant_id','question_id','cohort','transcription','sentence_score','vocabulary_score']]
terms=scorer.terms
coverage=[]
for concept in scorer.concepts:
    names=[concept['term'],*concept['aliases']];hits=[t for t in terms if normalize(t['term']) in [normalize(x) for x in names]]
    coverage.append(dict(concept=concept['term'],canonical_exact=concept['term'].lower() in scorer.exact,any_alias_exact=bool(hits),existing_terms='|'.join(t['term'] for t in hits),provisional_level=concept['level'],basis=concept['basis']))
pd.DataFrame(coverage).to_csv(HERE/'material_concept_coverage.csv',index=False,encoding='utf-8-sig')
trace=[]
for i,r in df.iterrows():
    v1,tr1=scorer.v1(r.transcription);v2,tr2=scorer.v2(r.transcription)
    df.loc[i,'vocabulary_v1']=v1;df.loc[i,'vocabulary_v2']=v2
    trace.append(dict(participant_id=r.participant_id,question_id=r.question_id,text=r.transcription,v1=v1,v2=v2,v1_trace=tr1,v2_trace=tr2))
    if (i+1)%12==0:
        df.iloc[:i+1].to_csv(HERE/'features_progress.csv',index=False,encoding='utf-8-sig');print(f'[特徴再算出] {i+1}/168',flush=True)
df.to_csv(HERE/'recomputed_text_features_168.csv',index=False,encoding='utf-8-sig')
(HERE/'scoring_traces_168.json').write_text(json.dumps(trace,ensure_ascii=False,indent=2),encoding='utf-8')
# 同じ入力の順序を変えて再計算。値の選別をせず最初の結果と一致を確認。
repeat=[]
for trial in range(3):
    order=np.random.permutation(len(df))
    for i in order:
        r=df.iloc[i];v1,_=scorer.v1(r.transcription);v2,_=scorer.v2(r.transcription)
        repeat.append(dict(trial=trial,participant_id=r.participant_id,question_id=r.question_id,v1_abs_diff=abs(v1-r.vocabulary_v1),v2_abs_diff=abs(v2-r.vocabulary_v2)))
    print('[安定性] 再計算',trial+1,'/3',flush=True)
pd.DataFrame(repeat).to_csv(HERE/'stable_repeat_checks.csv',index=False,encoding='utf-8-sig')
assert max(x['v1_abs_diff'] for x in repeat)==0 and max(x['v2_abs_diff'] for x in repeat)==0
# 実際の旧処理を固定した候補語・埋め込みで反復し、曖昧な一般語取得を監査。
spec=importlib.util.spec_from_file_location('legacy',ROOT/'20260803/理解度推定.py');legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
legacy.term_candidates=lambda text:candidates(text,nlp)
events=[]
class Cursor:
    def __init__(self,c):self.c=c
    def __enter__(self):return self
    def __exit__(self,*a):self.c.close()
    def execute(self,sql,args=None):self.sql=sql;self.args=args;return self.c.execute(sql,args)
    def fetchone(self):
        result=self.c.fetchone()
        if 'FROM vocab_difficulty' in self.sql:events.append(dict(trial=current[0],answer=current[1],term=self.args[0],difficulty=result[0] if result else None))
        return result
class Conn:
    def __init__(self,c):self.c=c
    def cursor(self):return Cursor(self.c.cursor())
conn=connect();repo=legacy.PerovskiteRepository.__new__(legacy.PerovskiteRepository);repo.connection=Conn(conn);repo.embedder=type('E',(),{'encode':staticmethod(encode)})();current=[0,''];legacy_checks=[]
for trial in range(6):
    for i in ([0,7,14] if trial%2==0 else [14,7,0]):
        r=old.iloc[i];current[:]=[trial,r.audio_file];v=repo.vocabulary_score(r.transcription)
        legacy_checks.append(dict(trial=trial,answer=r.audio_file,score=v))
        print('[旧処理反復]',trial,r.audio_file,v,flush=True)
pd.DataFrame(legacy_checks).to_csv(HERE/'legacy_repeat_scores.csv',index=False,encoding='utf-8-sig');pd.DataFrame(events).to_csv(HERE/'legacy_general_lookup_trace.csv',index=False,encoding='utf-8-sig');conn.close()
# ラベルに依存しない検索健全性チェック。理解度の正答ベンチマークではない。
tests=[('negative','今日はいい天気です'),('negative','わかりません'),('negative','ごめんなさい分かんないです'),('negative','一方で多くの研究者が検証しています'),('negative','Author(s ACS RSC Advances'),('negative','年度の計画を確認した'),('negative','ものの厚みが薄くて済む')]
tests += [('concept',c['term']) for c in scorer.concepts]
quality=[]
for typ,text in tests:
    v1,tr1=scorer.v1(text);v2,tr2=scorer.v2(text);quality.append(dict(type=typ,text=text,v1=v1,v2=v2,v2_concepts='|'.join(t['term'] for t in tr2)))
pd.DataFrame(quality).to_csv(HERE/'retrieval_quality_tests.csv',index=False,encoding='utf-8-sig')
assert all(q['v2']==0 for q in quality if q['type']=='negative')
# 別のバージョン付きローカルDBとして保存。元PostgreSQLは更新しない。
db=sqlite3.connect(HERE/'Perovskite_vocab_audited.sqlite')
pd.DataFrame([{k:v for k,v in t.items() if k!='embedding'} for t in terms]).to_sql('legacy_terms',db,if_exists='replace',index=False)
pd.DataFrame(json.loads((HERE/'general_matches_snapshot.json').read_text())).drop_duplicates(['lemma','source','difficulty']).to_sql('general_lexicon_unique',db,if_exists='replace',index=False)
pd.DataFrame([dict(canonical=c['term'],level=c['level'],level_status='provisional_requires_human_review',basis=c['basis'],source='1_reading_material (1).pdf') for c in scorer.concepts]).to_sql('material_concepts',db,if_exists='replace',index=False)
pd.DataFrame([dict(canonical=c['term'],alias=a) for c in scorer.concepts for a in [c['term'],*c['aliases']]]).to_sql('concept_aliases',db,if_exists='replace',index=False)
db.close()
meta=dict(external_network=False,postgres_readonly=True,python=platform.python_version(),torch=torch.__version__,spacy=spacy.__version__,ginza=nlp.meta,embedding_model='pfnet/plamo-embedding-1b',v1_policy='exact branch unchanged; semantic tie lower id; general=min(all matched source levels)',v2_policy='longest exact material concept aliases, deduplicate concepts; provisional rubric levels',repeat_max_error=0.,labels_used_in_scoring=False,scoring_code_sha256=hashlib.sha256((HERE/'scorer.py').read_bytes()).hexdigest(),concepts_sha256=hashlib.sha256((HERE/'concepts.json').read_bytes()).hexdigest())
(HERE/'feature_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
print('特徴再算出・反復監査・別DB出力完了',flush=True)
