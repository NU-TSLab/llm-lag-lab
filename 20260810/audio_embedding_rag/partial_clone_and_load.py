#!/usr/bin/env python3
"""Safely copy only hierarchy retrieval tables, then load audio RAG data."""
from __future__ import annotations
import argparse,csv,json,tempfile
from pathlib import Path
from urllib.parse import urlparse,urlunparse
import numpy as np,psycopg2
from psycopg2 import sql
from psycopg2.extras import Json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];SOURCE='Perovskite_tree_db_20260807';TARGET='Perovskite_tree_db_audio_20260810'
def base():
 line=next(x for x in (ROOT/'.env').read_text().splitlines() if x.startswith('PGVECTOR_CONNECTION_STRING='));return line.split('=',1)[1].strip().strip('"').strip("'")
def db(uri,name):
 u=urlparse(uri);return urlunparse((u.scheme,u.netloc,'/'+name,u.params,u.query,u.fragment))
def vec(v):return '['+','.join(f'{float(x):.8f}' for x in v)+']'
DDL='''CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE metadata(id integer PRIMARY KEY,title text,author text,affiliation text,publication_date text,pdf_name text);
CREATE TABLE documents(id integer PRIMARY KEY,content text,embedding vector(2048),metadata_id integer REFERENCES metadata(id),domain text,level smallint,path text,page integer,section text,content_hash text);
CREATE TABLE hierarchy_nodes(node_id bigint PRIMARY KEY,metadata_id integer NOT NULL REFERENCES metadata(id),parent_id bigint,level smallint NOT NULL,node_kind text NOT NULL,type text NOT NULL,classification_confidence double precision NOT NULL,content text NOT NULL,embedding vector(2048) NOT NULL,source_text text NOT NULL,source_location text NOT NULL,metadata jsonb NOT NULL DEFAULT '{}',source_document_id integer NOT NULL UNIQUE REFERENCES documents(id),created_at timestamptz NOT NULL DEFAULT now());
ALTER TABLE hierarchy_nodes ADD CONSTRAINT hierarchy_parent_fk FOREIGN KEY(parent_id) REFERENCES hierarchy_nodes(node_id);
CREATE INDEX hierarchy_nodes_metadata_idx ON hierarchy_nodes(metadata_id);CREATE INDEX hierarchy_nodes_parent_idx ON hierarchy_nodes(parent_id);CREATE INDEX hierarchy_nodes_level_type_idx ON hierarchy_nodes(level,type);CREATE INDEX hierarchy_nodes_kind_idx ON hierarchy_nodes(node_kind);'''
COLS={'metadata':'id,title,author,affiliation,publication_date,pdf_name','documents':'id,content,embedding,metadata_id,domain,level,path,page,section,content_hash','hierarchy_nodes':'node_id,metadata_id,parent_id,level,node_kind,type,classification_confidence,content,embedding,source_text,source_location,metadata,source_document_id,created_at'}
def clone():
 b=base();admin=psycopg2.connect(b);admin.autocommit=True
 with admin.cursor() as c:c.execute("select 1 from pg_database where datname=%s",(TARGET,));exists=c.fetchone()
 if not exists:
  with admin.cursor() as c:c.execute(sql.SQL('create database {}').format(sql.Identifier(TARGET)))
 admin.close();target=psycopg2.connect(db(b,TARGET));source=psycopg2.connect(db(b,SOURCE));target.autocommit=False
 try:
  with target.cursor() as c:c.execute("select to_regclass('public.hierarchy_nodes')");ready=c.fetchone()[0]
  if not ready:
   with target.cursor() as c:c.execute(DDL)
   for table,cols in COLS.items():
    with tempfile.TemporaryFile(mode='w+',encoding='utf-8') as f:
     with source.cursor() as s:s.copy_expert(f'COPY (SELECT {cols} FROM {table} ORDER BY 1) TO STDOUT',f)
     f.seek(0)
     with target.cursor() as t:t.copy_expert(f'COPY {table}({cols}) FROM STDIN',f)
    print('copied',table,flush=True)
   target.commit()
 finally:source.close();target.close()
def load_audio():
 b=base();conn=psycopg2.connect(db(b,TARGET));manifest=json.loads((HERE/'embedding_manifest.json').read_text());
 try:
  with conn.cursor() as c:
   c.execute((HERE/'migration.sql').read_text());c.execute((HERE/'migration_002_links_policies.sql').read_text());ids={}
   for r in manifest['records']:
    duration=float(np.load(HERE/'isolated_parts'/f'wavlm_base_plus_{Path(r["audio_file"]).stem}.npz')['duration']);c.execute('''INSERT INTO audio_embedding_rag.responses(participant_id,question_no,audio_file,true_label,test_score,transcript,duration_seconds,metadata) VALUES(%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(audio_file) DO UPDATE SET transcript=excluded.transcript RETURNING response_id''',(r['participant_id'],r['question_no'],r['audio_file'],r['true_label'],r['test_score'],r['transcript'],duration,Json({'source':'audio_inputs','transcription':'human_reference'})));ids[r['audio_file']]=c.fetchone()[0]
   for short,m in manifest['models'].items():
    x=np.load(HERE/m['file']);
    for i,r in enumerate(manifest['records']):c.execute('''INSERT INTO audio_embedding_rag.embeddings(response_id,model_name,model_revision,layer,pooling,dimensions,embedding,l2_norm_before) VALUES(%s,%s,%s,12,'mean',768,%s::vector,%s) ON CONFLICT(response_id,model_name,layer,pooling) DO UPDATE SET embedding=excluded.embedding''',(ids[r['audio_file']],m['model_name'],m['revision'],vec(x['layer_12'][i]),float(x['norm_12'][i])))
   queries=np.load(ROOT/'20260803/hierarchy_retrieval_validation/query_embeddings.npz',allow_pickle=True)['vectors'];qmap={}
   with (ROOT/'0618_features.csv').open(encoding='utf-8-sig',newline='') as f:
    for i,r in enumerate(csv.DictReader(f)):qmap[r['ファイル名']]=queries[i]
   for n,(name,rid) in enumerate(ids.items(),1):
    literal=vec(qmap[name]);c.execute('SELECT node_id,1-(embedding <=> %s::vector) FROM hierarchy_nodes ORDER BY embedding <=> %s::vector LIMIT 3',(literal,literal))
    for rank,(node,sim) in enumerate(c.fetchall(),1):c.execute("INSERT INTO audio_embedding_rag.response_hierarchy_links VALUES(%s,%s,%s,%s,'plamo_text_top3') ON CONFLICT DO NOTHING",(rid,node,rank,sim))
    if n%20==0:print('hierarchy links',n,'/120',flush=True)
   rr=json.loads((HERE/'retrieval_evaluation_report.json').read_text());gr=json.loads((HERE/'guarded_retrieval_report.json').read_text());policies=[('same_question_prototype',{'candidate_filter':'same question, different participant','model':'WavLM Base Plus','aggregation':'six-question confidence weighted'},rr['best_fixed_metrics'],False,'Audio-only 50%; explanatory evidence only.'),('guarded_multimodel_rag',{'models':['WavLM Base Plus','HuBERT Base LS960'],'fallback':'corrected fixed fusion','override':'only model agreement and calibrated margin'},gr['nested'],True,'Nested LOPO retained fallback in all folds; retrieval cannot overwrite prediction.')]
   for p,conf,eva,adopt,why in policies:c.execute('INSERT INTO audio_embedding_rag.retrieval_policies VALUES(%s,%s,%s,%s,%s,now()) ON CONFLICT(policy_name) DO UPDATE SET configuration=excluded.configuration,evaluation=excluded.evaluation,adopted=excluded.adopted,rationale=excluded.rationale',(p,Json(conf),Json(eva),adopt,why))
  conn.commit()
 finally:conn.close()
def validate():
 conn=psycopg2.connect(db(base(),TARGET))
 with conn.cursor() as c:c.execute('SELECT (SELECT count(*) FROM hierarchy_nodes),(SELECT count(*) FROM audio_embedding_rag.responses),(SELECT count(*) FROM audio_embedding_rag.embeddings),(SELECT count(*) FROM audio_embedding_rag.response_hierarchy_links),(SELECT count(*) FROM audio_embedding_rag.retrieval_policies)');x=c.fetchone()
 conn.close();r=dict(zip(['hierarchy_nodes','audio_responses','audio_embeddings','hierarchy_links','retrieval_policies'],x));r['database']=TARGET;(HERE/'database_validation.json').write_text(json.dumps(r,ensure_ascii=False,indent=2));print(json.dumps(r,ensure_ascii=False,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['clone','load','validate']);a=p.parse_args();{'clone':clone,'load':load_audio,'validate':validate}[a.stage]()
