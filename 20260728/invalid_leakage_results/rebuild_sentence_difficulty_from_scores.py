#!/usr/bin/env python3
"""理解度スコア.csvからLOPO対応sentence_difficultyを再構築する。"""
from __future__ import annotations
import argparse,csv,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import psycopg2
from psycopg2.extras import execute_values
from embedding_utils import PlamoEmbedder

DB_URLS={
 'Perovskite_db':'postgresql://postgres:<DB_PASSWORD>@localhost:5432/Perovskite_db',
 'Perovskite_db_ja':'postgresql://postgres:<DB_PASSWORD>@localhost:5432/Perovskite_db_ja',
}
LABEL_TO_DIFFICULTY={'低':1,'中':2,'高':3}
def participant(filename):return re.sub(r'_q\d+(?:-\d+)?$','',Path(filename).stem,flags=re.I)
def vec(v):return '['+','.join(f'{float(x):.8f}' for x in v)+']'
def load(path):
 with path.open(encoding='cp932',newline='') as f:rows=list(csv.DictReader(f))
 required={'ファイル名','文字起こし','点数によるラベル'}
 if not rows or not required<=set(rows[0]):raise ValueError(f'必要列不足: {required-set(rows[0] if rows else [])}')
 result=[]
 for row in rows:
  label=row['点数によるラベル'].strip();text=row['文字起こし'].strip()
  if label not in LABEL_TO_DIFFICULTY or not text:continue
  result.append((text,LABEL_TO_DIFFICULTY[label],participant(row['ファイル名'].strip())))
 return result

def rebuild(db,url,rows,embeddings,backup):
 conn=psycopg2.connect(url)
 try:
  with conn:
   with conn.cursor() as cur:
    cur.execute(f'CREATE TABLE IF NOT EXISTS {backup} AS TABLE sentence_difficulty')
    cur.execute('ALTER TABLE sentence_difficulty ADD COLUMN IF NOT EXISTS participant_id text')
    cur.execute('ALTER TABLE sentence_difficulty ADD COLUMN IF NOT EXISTS source text')
    cur.execute('TRUNCATE sentence_difficulty RESTART IDENTITY')
    values=[(text,difficulty,vec(embedding),pid,'perovskite/理解度スコア.csv:点数によるラベル') for (text,difficulty,pid),embedding in zip(rows,embeddings)]
    execute_values(cur,'INSERT INTO sentence_difficulty(text,difficulty,vector,participant_id,source) VALUES %s',values,template='(%s,%s,%s::vector,%s,%s)')
    cur.execute('CREATE INDEX IF NOT EXISTS sentence_difficulty_participant_idx ON sentence_difficulty(participant_id)')
    cur.execute('SELECT difficulty,count(*),count(vector),count(DISTINCT participant_id) FROM sentence_difficulty GROUP BY difficulty ORDER BY difficulty')
    print(db,cur.fetchall())
 finally:conn.close()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--scores',type=Path,default=ROOT/'perovskite'/'理解度スコア.csv');ap.add_argument('--databases',nargs='+',choices=DB_URLS,default=list(DB_URLS));ap.add_argument('--backup-name',default='sentence_difficulty_backup_20260728');ap.add_argument('--apply',action='store_true');args=ap.parse_args()
 rows=load(args.scores);print('rows',len(rows),'participants',len({r[2] for r in rows}))
 from collections import Counter
 print('difficulty',Counter(r[1] for r in rows))
 if not args.apply:print('dry-run: --applyでDBへ反映');return
 model=PlamoEmbedder();embeddings=[]
 for i,(text,_,_) in enumerate(rows,1):
  embeddings.append(model.encode(text));print(f'\rembedding {i}/{len(rows)}',end='',flush=True)
 print()
 for db in args.databases:rebuild(db,DB_URLS[db],rows,embeddings,args.backup_name)
if __name__=='__main__':main()
