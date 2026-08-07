#!/usr/bin/env python3
"""既存DBを変更せず、根拠・信頼度付きの3階層ツリーDBを新規構築する。"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import psycopg2
from psycopg2.extras import execute_values, Json

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/'config.json').read_text(encoding='utf-8'))
TARGET=CFG['database_name']; SOURCE=CFG['source_database']

RULES={
 '概要':[r'abstract|summary|overview|概要|要旨|総論|まとめ|conclusions?'],
 '目的':[r'purpose|objective|aim(?:s)?\b|本研究.{0,20}目的|目的とする|検討することを目的'],
 '背景':[r'background|introduction|related work|背景|緒言|はじめに|従来|先行研究'],
 '原理':[r'principle|mechanism|theory|model|原理|機構|理論|モデル|動作原理'],
 '材料':[r'materials?|composition|compound|材料|組成|化合物|溶液|試薬'],
 '作製':[r'fabrication|preparation|deposition|spin.coat|anneal|作製|成膜|塗布|焼成|合成'],
 '手法':[r'methods?|procedure|algorithm|approach|手法|方法|アルゴリズム|解析法'],
 '実験条件':[r'experimental|conditions?|parameter|temperature|humidity|実験条件|測定条件|パラメータ|温度|湿度'],
 '評価':[r'evaluation|measurement|characteri[sz]ation|metric|評価|測定|解析|指標'],
 '結果':[r'results?|performance|efficiency|結果|性能|効率|得られた|示した'],
 '考察':[r'discussion|suggests?|indicat(?:e|es|ed)|考察|示唆|原因と考え'],
 '課題':[r'challenge|future work|課題|今後|改善が必要|未解決'],
 '制約':[r'limitation|constraint|drawback|制約|限界|欠点|問題点'],
 '参考文献':[r'references?|bibliography|参考文献'],
}

def admin(command,database='postgres',capture=False):
 env=os.environ.copy(); env['PGPASSWORD']=env['PEROVSKITE_PG_PASSWORD']
 base=['psql','-v','ON_ERROR_STOP=1','-h','localhost','-U',env.get('PEROVSKITE_PG_USER','postgres'),'-d',database]
 return subprocess.run(base+command,env=env,text=True,check=True,capture_output=capture)

def exists(name):
 out=admin(['-Atqc',f"SELECT 1 FROM pg_database WHERE datname='{name}'"],capture=True).stdout.strip()
 return out=='1'

def connect(name):
 return psycopg2.connect(host='localhost',user=os.getenv('PEROVSKITE_PG_USER','postgres'),
  password=os.environ['PEROVSKITE_PG_PASSWORD'],dbname=name)

def classify(section,content,old_level):
 heading=re.sub(r'\s+',' ',section or '').lower(); body=re.sub(r'\s+',' ',content).lower()
 scores={}; evidence={}
 for kind,patterns in RULES.items():
  hits=[]; score=0
  for pattern in patterns:
   if re.search(pattern,heading,re.I): score+=5; hits.append('heading:'+pattern)
   count=min(3,len(re.findall(pattern,body,re.I)))
   if count: score+=count; hits.append(f'body:{pattern}:{count}')
  if score: scores[kind]=score; evidence[kind]=hits
 if not scores:
  fallback={1:'概要',2:'結果',3:'専門詳細'}.get(old_level,'専門詳細')
  return fallback,.35,['fallback_old_level']
 ordered=sorted(scores.items(),key=lambda x:(-x[1],x[0])); best,top=ordered[0]
 second=ordered[1][1] if len(ordered)>1 else 0
 confidence=min(.98,.55+.06*top+.04*(top-second))
 return best,confidence,evidence[best]

def section_key(section,page):
 key=re.sub(r'\s+',' ',section or '').strip().lower()
 return key if key else f'__unheaded_page_{page}'

def main():
 if not exists(SOURCE): raise RuntimeError(f'missing source DB: {SOURCE}')
 created=False
 if not exists(TARGET):
  admin(['-c',f'CREATE DATABASE "{TARGET}" TEMPLATE "{SOURCE}"']); created=True
 admin(['-f',str(HERE/'migrations/001_improved_hierarchy.sql')],TARGET)
 conn=connect(TARGET); conn.autocommit=False
 report={'database':TARGET,'source_database':SOURCE,'database_created':created}
 try:
  with conn.cursor() as cur:
   cur.execute('''SELECT d.id,d.metadata_id,d.content,d.embedding,d.page,coalesce(d.section,''),
                         d.level,d.content_hash,m.pdf_name
                  FROM documents d JOIN metadata m ON m.id=d.metadata_id
                  WHERE d.embedding IS NOT NULL ORDER BY d.metadata_id,coalesce(d.page,0),d.id''')
   docs=cur.fetchall()
  grouped=defaultdict(list)
  for row in docs: grouped[row[1]].append(row)
  inserted=[]; audit=[]
  with conn.cursor() as cur:
   for metadata_id,rows in grouped.items():
    classified=[]
    for row in rows:
     kind,conf,evidence=classify(row[5],row[2],row[6])
     classified.append({'row':row,'type':kind,'confidence':conf,'evidence':evidence})
    root_index=min(range(len(classified)),key=lambda i:(
      0 if classified[i]['type'] in {'概要','目的'} else 1,
      0 if re.search(r'abstract|概要|要旨',classified[i]['row'][5],re.I) else 1,
      classified[i]['row'][4] or 0,classified[i]['row'][0]))
    root=classified[root_index]; row=root['row']
    meta={'classification_method':'heading_content_rules_v2','classification_evidence':root['evidence'],
          'content_hash':row[7] or hashlib.sha256(row[2].encode()).hexdigest(),'embedding_reused':True,
          'original_level':row[6],'source_pdf':row[8]}
    cur.execute('''INSERT INTO hierarchy_nodes(metadata_id,parent_id,level,node_kind,type,
      classification_confidence,content,embedding,source_text,source_location,metadata,source_document_id)
      VALUES(%s,NULL,0,'paper_root',%s,%s,%s,%s,%s,%s,%s,%s) RETURNING node_id''',
      (metadata_id,root['type'],root['confidence'],row[2],row[3],row[2],f'PDF={row[8]}, page={row[4]}, section={row[5]}',Json(meta),row[0]))
    root_id=cur.fetchone()[0]; section_roots={}
    for i,item in enumerate(classified):
     if i==root_index: continue
     row=item['row']; key=section_key(row[5],row[4])
     if key not in section_roots:
      level=1; node_kind='section_root'; parent=root_id
     else:
      level=2; node_kind='detail'; parent=section_roots[key]
     meta={'classification_method':'heading_content_rules_v2','classification_evidence':item['evidence'],
           'content_hash':row[7] or hashlib.sha256(row[2].encode()).hexdigest(),'embedding_reused':True,
           'original_level':row[6],'source_pdf':row[8],'section_key':key}
     cur.execute('''INSERT INTO hierarchy_nodes(metadata_id,parent_id,level,node_kind,type,
       classification_confidence,content,embedding,source_text,source_location,metadata,source_document_id)
       VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING node_id''',
       (metadata_id,parent,level,node_kind,item['type'],item['confidence'],row[2],row[3],row[2],
        f'PDF={row[8]}, page={row[4]}, section={row[5]}',Json(meta),row[0]))
     node_id=cur.fetchone()[0]
     if key not in section_roots: section_roots[key]=node_id
  conn.commit()
  with conn.cursor() as cur:
   cur.execute('SELECT level,count(*) FROM hierarchy_nodes GROUP BY level ORDER BY level'); levels=dict(cur.fetchall())
   cur.execute('SELECT type,count(*) FROM hierarchy_nodes GROUP BY type ORDER BY type'); types=dict(cur.fetchall())
   cur.execute('SELECT node_kind,count(*) FROM hierarchy_nodes GROUP BY node_kind ORDER BY node_kind'); kinds=dict(cur.fetchall())
   cur.execute('''SELECT count(*) FILTER(WHERE embedding IS NULL),count(*) FILTER(WHERE source_text=''),
     count(*) FILTER(WHERE level>0 AND parent_id IS NULL),count(*) FILTER(WHERE metadata->>'embedding_reused'='true'),
     avg(classification_confidence) FROM hierarchy_nodes'''); integrity=cur.fetchone()
   cur.execute('''SELECT count(*) FROM hierarchy_nodes c JOIN hierarchy_nodes p ON p.node_id=c.parent_id
                  WHERE p.metadata_id<>c.metadata_id OR p.level>=c.level'''); invalid=cur.fetchone()[0]
  report.update({'papers':len(grouped),'nodes':len(docs),'level_counts':levels,'type_counts':types,
   'node_kind_counts':kinds,'null_embeddings':integrity[0],'empty_sources':integrity[1],
   'nonroot_without_parent':integrity[2],'reused_embeddings':integrity[3],
   'mean_classification_confidence':float(integrity[4]),'invalid_parent_relations':invalid})
  if report['papers']!=40 or report['nodes']!=3691 or any((integrity[0],integrity[1],integrity[2],invalid)):
   raise RuntimeError(report)
  (HERE/'improved_db_build_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
  print(json.dumps(report,ensure_ascii=False,indent=2))
 finally: conn.close()

if __name__=='__main__': main()
