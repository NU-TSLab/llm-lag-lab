from pathlib import Path
import re,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import pandas as pd, numpy as np, psycopg2
from embedding_utils import PlamoEmbedder

def pid(x):return re.sub(r'_q\d+(?:-\d+)?$','',Path(str(x)).stem,flags=re.I)
def vec(v):return '['+','.join(f'{float(x):.8f}' for x in v)+']'
def label(s):return '低' if s<=1 else '中' if s<=2 else '高'
raw=pd.read_csv('0618_features.csv',encoding='utf-8-sig');scores=pd.read_csv('score.csv',encoding='cp932').iloc[:,:3];scores.columns=['participant_id','test_score','true_label'];raw['participant_id']=raw['ファイル名'].map(pid);raw['文字起こしテキスト']=raw['文字起こしテキスト'].fillna('').astype(str)
model=PlamoEmbedder();conn=psycopg2.connect('postgresql://postgres:<DB_PASSWORD>@localhost:5432/Perovskite_db');records=[]
for i,row in raw.iterrows():
 q=vec(model.encode(row['文字起こしテキスト']))
 for metric,op in [('euclidean','<->'),('cosine','<=>')]:
  with conn.cursor() as c:
   c.execute(f'''SELECT difficulty,vector {op} %s::vector AS distance FROM sentence_difficulty WHERE (participant_id IS NULL OR participant_id<>%s) ORDER BY vector {op} %s::vector LIMIT 9''',(q,row['participant_id'],q));neighbors=c.fetchall()
  for k in [1,3,5,7,9]:
   ns=neighbors[:k];plain=float(np.mean([x[0] for x in ns]));w=np.array([1/(float(x[1])+1e-6) for x in ns]);weighted=float(np.average([x[0] for x in ns],weights=w))
   records += [{'participant_id':row['participant_id'],'filename':row['ファイル名'],'metric':metric,'aggregation':'mean','k':k,'sentence_score':plain},{'participant_id':row['participant_id'],'filename':row['ファイル名'],'metric':metric,'aggregation':'distance_weighted','k':k,'sentence_score':weighted}]
 print(f'\r{i+1}/{len(raw)}',end='',flush=True)
print();conn.close();detail=pd.DataFrame(records);detail.to_csv('20260728/results/authored_trials/v1_sentence_retrieval_detail.csv',index=False,encoding='utf-8-sig')
part=detail.groupby(['metric','aggregation','k','participant_id'],as_index=False).sentence_score.mean().merge(scores[['participant_id','true_label']],on='participant_id');summary=[]
for keys,g in part.groupby(['metric','aggregation','k']):
 pred=g.sentence_score.map(label);summary.append({'metric':keys[0],'aggregation':keys[1],'k':keys[2],'correct':int((pred==g.true_label).sum()),'total':len(g),'accuracy':float((pred==g.true_label).mean()),'low_pred':int((pred=='低').sum()),'mid_pred':int((pred=='中').sum()),'high_pred':int((pred=='高').sum()),'score_min':g.sentence_score.min(),'score_mean':g.sentence_score.mean(),'score_max':g.sentence_score.max()})
out=pd.DataFrame(summary).sort_values(['accuracy','k'],ascending=[False,True]);out.to_csv('20260728/results/authored_trials/v1_sentence_retrieval_summary.csv',index=False,encoding='utf-8-sig');print(out.to_string(index=False))
