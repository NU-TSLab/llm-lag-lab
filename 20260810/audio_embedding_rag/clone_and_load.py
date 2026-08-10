#!/usr/bin/env python3
"""Clone the improved hierarchy DB, then load speech embeddings and hierarchy links."""
from __future__ import annotations
import csv,json,os,subprocess
from pathlib import Path
from urllib.parse import urlparse,urlunparse
import numpy as np
import psycopg2
from psycopg2 import sql
from psycopg2.extras import Json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SOURCE='Perovskite_tree_db_20260807';TARGET='Perovskite_tree_db_audio_20260810'
def dsn():
 line=next(x for x in (ROOT/'.env').read_text().splitlines() if x.startswith('PGVECTOR_CONNECTION_STRING='));return line.split('=',1)[1].strip().strip('"').strip("'")
def uri_db(uri,name):
 u=urlparse(uri);return urlunparse((u.scheme,u.netloc,'/'+name,u.params,u.query,u.fragment))
def read(path,enc='utf-8-sig'):
 with path.open(encoding=enc,newline='') as f:return list(csv.DictReader(f))
def vec(v):return '['+','.join(f'{float(x):.8f}' for x in v)+']'
def ensure_clone(base):
 conn=psycopg2.connect(base);conn.autocommit=True
 with conn.cursor() as c:
  c.execute('select 1 from pg_database where datname=%s',(TARGET,));exists=c.fetchone() is not None
  if not exists:c.execute(sql.SQL('create database {}').format(sql.Identifier(TARGET)))
 conn.close()
 if exists:return False
 u=urlparse(base);env=os.environ.copy();env['PGPASSWORD']=u.password or ''
 common=['-h',u.hostname or 'localhost','-p',str(u.port or 5432),'-U',u.username or 'postgres']
 dump=Path('/tmp/perovskite_tree_audio_20260810.dump')
 subprocess.run(['pg_dump',*common,'-Fc','--no-owner','--no-acl','-f',str(dump),SOURCE],env=env,check=True)
 subprocess.run(['pg_restore',*common,'--no-owner','--no-acl','-d',TARGET,str(dump)],env=env,check=True)
 return True
def main():
 base=dsn();cloned=ensure_clone(base);conn=psycopg2.connect(uri_db(base,TARGET));conn.autocommit=False
 try:
  with conn.cursor() as c:
   c.execute((HERE/'migration.sql').read_text());c.execute((HERE/'migration_002_links_policies.sql').read_text())
   manifest=json.loads((HERE/'embedding_manifest.json').read_text());ids={}
   for r in manifest['records']:
    duration=float(np.load(HERE/'isolated_parts'/f'wavlm_base_plus_{Path(r["audio_file"]).stem}.npz')['duration'])
    c.execute('''INSERT INTO audio_embedding_rag.responses(participant_id,question_no,audio_file,true_label,test_score,transcript,duration_seconds,metadata)
      VALUES(%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(audio_file) DO UPDATE SET transcript=excluded.transcript,metadata=excluded.metadata RETURNING response_id''',
      (r['participant_id'],r['question_no'],r['audio_file'],r['true_label'],r['test_score'],r['transcript'],duration,Json({'source':'audio_inputs','transcription':'human_reference'})));ids[r['audio_file']]=c.fetchone()[0]
   for short,m in manifest['models'].items():
    data=np.load(HERE/m['file']);vectors=data['layer_12'];norms=data['norm_12']
    for i,r in enumerate(manifest['records']):
     c.execute('''INSERT INTO audio_embedding_rag.embeddings(response_id,model_name,model_revision,layer,pooling,dimensions,embedding,l2_norm_before)
      VALUES(%s,%s,%s,12,'mean',768,%s::vector,%s) ON CONFLICT(response_id,model_name,layer,pooling) DO UPDATE SET embedding=excluded.embedding,l2_norm_before=excluded.l2_norm_before''',(ids[r['audio_file']],m['model_name'],m['revision'],vec(vectors[i]),float(norms[i])))
   raw=read(ROOT/'0618_features.csv');queries=np.load(ROOT/'20260803/hierarchy_retrieval_validation/query_embeddings.npz',allow_pickle=True)['vectors'];qmap={r['ファイル名']:queries[i] for i,r in enumerate(raw)}
   for name,rid in ids.items():
    literal=vec(qmap[name]);c.execute('SELECT node_id,1-(embedding <=> %s::vector) similarity FROM hierarchy_nodes ORDER BY embedding <=> %s::vector LIMIT 3',(literal,literal))
    for rank,(node,similarity) in enumerate(c.fetchall(),1):c.execute('''INSERT INTO audio_embedding_rag.response_hierarchy_links(response_id,node_id,rank,similarity,link_method) VALUES(%s,%s,%s,%s,'plamo_text_top3') ON CONFLICT DO NOTHING''',(rid,node,rank,similarity))
   retrieval=json.loads((HERE/'retrieval_evaluation_report.json').read_text());guard=json.loads((HERE/'guarded_retrieval_report.json').read_text())
   policies=[('same_question_prototype',{'model':'WavLM Base Plus','candidate_filter':'same_question AND different_participant','aggregation':'confidence weighted over six answers'},retrieval['best_fixed_metrics'],False,'Audio-only accuracy 50%; evidence display only.'),('guarded_multimodel_rag',{'models':['WavLM Base Plus','HuBERT Base LS960'],'rule':'correct baseline only when models agree and margin passes threshold','fallback':'corrected text+vocabulary+legacy audio baseline'},guard['nested'],True,'Nested LOPO selected fallback for all 20 folds; do not overwrite baseline, return retrieval evidence and uncertainty.')] 
   for name,config,evaluation,adopted,reason in policies:c.execute('''INSERT INTO audio_embedding_rag.retrieval_policies(policy_name,configuration,evaluation,adopted,rationale) VALUES(%s,%s,%s,%s,%s) ON CONFLICT(policy_name) DO UPDATE SET configuration=excluded.configuration,evaluation=excluded.evaluation,adopted=excluded.adopted,rationale=excluded.rationale''',(name,Json(config),Json(evaluation),adopted,reason))
   c.execute('''SELECT (SELECT count(*) FROM hierarchy_nodes),(SELECT count(*) FROM audio_embedding_rag.responses),(SELECT count(*) FROM audio_embedding_rag.embeddings),(SELECT count(*) FROM audio_embedding_rag.response_hierarchy_links),(SELECT count(*) FROM audio_embedding_rag.retrieval_policies),(SELECT count(*) FROM audio_embedding_rag.embeddings WHERE abs(vector_norm(embedding)-1)>1e-5)''');counts=c.fetchone()
  conn.commit()
 finally:conn.close()
 report={'source_database':SOURCE,'target_database':TARGET,'cloned_now':cloned,'hierarchy_nodes':counts[0],'audio_responses':counts[1],'audio_embeddings':counts[2],'hierarchy_links':counts[3],'retrieval_policies':counts[4],'non_unit_embeddings':counts[5]}
 (HERE/'database_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
