#!/usr/bin/env python3
"""Add a separated KISTEC auxiliary layer without importing protected corpus files."""
from __future__ import annotations
import json,os
from pathlib import Path
from urllib.parse import urlparse,urlunparse
import psycopg2

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
TARGET='Perovskite_tree_db_audio_20260810'
def connection_string():
    line=next(x for x in (ROOT/'.env').read_text(encoding='utf-8').splitlines() if x.startswith('PGVECTOR_CONNECTION_STRING='))
    u=urlparse(line.split('=',1)[1].strip().strip('"').strip("'"))
    return urlunparse((u.scheme,u.netloc,'/'+TARGET,u.params,u.query,u.fragment))
def main():
    conn=psycopg2.connect(connection_string());conn.autocommit=False
    try:
      with conn.cursor() as c:
        c.execute((HERE/'migration.sql').read_text(encoding='utf-8'))
        c.execute("""SELECT corpus_id,display_name,release_version,access_status,
          metadata->'public_summary' FROM external_auxiliary.corpora WHERE corpus_id='KISTEC'""");corpus=c.fetchone()
        c.execute("""SELECT
          (SELECT count(*) FROM external_auxiliary.speakers WHERE corpus_id='KISTEC'),
          (SELECT count(*) FROM external_auxiliary.tasks WHERE corpus_id='KISTEC'),
          (SELECT count(*) FROM external_auxiliary.responses WHERE corpus_id='KISTEC'),
          (SELECT count(*) FROM external_auxiliary.response_scores WHERE corpus_id='KISTEC'),
          (SELECT count(*) FROM external_auxiliary.speech_tag_counts WHERE corpus_id='KISTEC')""");counts=c.fetchone()
      conn.commit()
    except Exception:
      conn.rollback();raise
    finally:conn.close()
    report={'database':TARGET,'schema':'external_auxiliary','corpus':{'corpus_id':corpus[0],'display_name':corpus[1],'release_version':corpus[2],'access_status':corpus[3],'public_summary':corpus[4]},'loaded_counts':dict(zip(['speakers','tasks','responses','response_scores','speech_tag_counts'],counts)),'stage':'structure_and_registry_only','protected_corpus_downloaded':False,'internal_research_rows_modified':False,'external_transmission_of_internal_data':False}
    (HERE/'stage1_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
