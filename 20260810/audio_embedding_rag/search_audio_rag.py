#!/usr/bin/env python3
"""Explainable multi-stage audio RAG search for a registered response."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
from urllib.parse import urlparse,urlunparse
import numpy as np,psycopg2
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DB='Perovskite_tree_db_audio_20260810';LABELS=['低','中','高']
MODELS=['microsoft/wavlm-base-plus','facebook/hubert-base-ls960']
def dsn():
 line=next(x for x in (ROOT/'.env').read_text().splitlines() if x.startswith('PGVECTOR_CONNECTION_STRING='));u=line.split('=',1)[1].strip().strip('"').strip("'");p=urlparse(u);return urlunparse((p.scheme,p.netloc,'/'+DB,p.params,p.query,p.fragment))
def softmax(x,t=.07):
 z=(np.asarray(x)-max(x))/t;z=np.exp(np.clip(z,-50,50));return z/z.sum()
def baseline(name):
 with (ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv').open(encoding='utf-8-sig',newline='') as f:
  p=name.rsplit('_q',1)[0]
  for r in csv.DictReader(f):
   if r['participant_id']==p:return {'prediction':r['language_audio'],'score':float(r['language_audio_score'])}
 return None
def main():
 p=argparse.ArgumentParser();p.add_argument('audio_file');p.add_argument('--top-k',type=int,default=5);a=p.parse_args();conn=psycopg2.connect(dsn());result={'query':a.audio_file,'models':{}}
 try:
  with conn.cursor() as c:
   c.execute('SET LOCAL enable_indexscan=off')
   c.execute('SELECT response_id,participant_id,question_no,true_label,transcript FROM audio_embedding_rag.responses WHERE audio_file=%s',(a.audio_file,));q=c.fetchone()
   if not q:raise SystemExit(f'not registered: {a.audio_file}')
   rid,pid,qno,true,transcript=q;result['query_metadata']={'response_id':rid,'participant_id':pid,'question_no':qno,'true_label':true,'transcript':transcript};predictions=[]
   for model in MODELS:
    c.execute('SELECT embedding FROM audio_embedding_rag.embeddings WHERE response_id=%s AND model_name=%s',(rid,model));vector=c.fetchone()[0]
    c.execute('''SELECT r.audio_file,r.participant_id,r.true_label,r.transcript,1-(e.embedding <=> %s::vector) similarity
      FROM audio_embedding_rag.embeddings e JOIN audio_embedding_rag.responses r USING(response_id)
      WHERE e.model_name=%s AND r.question_no=%s AND r.participant_id<>%s ORDER BY e.embedding <=> %s::vector LIMIT %s''',(vector,model,qno,pid,vector,a.top_k));neighbors=[{'rank':i+1,'audio_file':x[0],'participant_id':x[1],'label':x[2],'transcript':x[3],'similarity':float(x[4])} for i,x in enumerate(c.fetchall())]
    evidence=[]
    for label in LABELS:
     c.execute('''SELECT 1-(avg(e.embedding) <=> %s::vector) FROM audio_embedding_rag.embeddings e JOIN audio_embedding_rag.responses r USING(response_id)
       WHERE e.model_name=%s AND r.question_no=%s AND r.participant_id<>%s AND r.true_label=%s''',(vector,model,qno,pid,label));evidence.append(float(c.fetchone()[0]))
    probs=softmax(evidence);prediction=LABELS[int(np.argmax(probs))];margin=float(np.sort(probs)[-1]-np.sort(probs)[-2]);predictions.append(prediction);result['models'][model]={'class_prototype_similarity':dict(zip(LABELS,evidence)),'class_probability':dict(zip(LABELS,map(float,probs))),'prediction':prediction,'margin':margin,'neighbors':neighbors}
   c.execute('''SELECT l.rank,l.similarity,n.level,n.type,n.content,n.source_location FROM audio_embedding_rag.response_hierarchy_links l JOIN hierarchy_nodes n USING(node_id) WHERE l.response_id=%s ORDER BY l.rank''',(rid,));result['hierarchy_evidence']=[{'rank':x[0],'similarity':float(x[1]),'level':x[2],'type':x[3],'content':x[4],'source_location':x[5]} for x in c.fetchall()]
   result['decision']={'wavlm_hubert_agree':len(set(predictions))==1,'retrieval_prediction':predictions[0] if len(set(predictions))==1 else None,'baseline':baseline(a.audio_file),'final_operation':'evidence_only_no_override','reason':'Nested participant-level LOPO retained the corrected fixed-fusion baseline in all 20 folds.'}
 finally:conn.close()
 print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
