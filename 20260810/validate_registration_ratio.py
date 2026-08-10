#!/usr/bin/env python3
"""Tree DBの登録割合が検索特徴と分類へ及ぼす影響を仮想間引きで検証する。"""
from __future__ import annotations
import csv, hashlib, json, math, os, re
from collections import defaultdict
from pathlib import Path
import numpy as np
import psycopg2
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
LABELS=['低','中','高']; C_VALUES=(.001,.01,.1,1.,10.)
RAW_AUDIO=['MFCC7_標準偏差','0.5秒超ポーズ数','MFCC11_最小','MFCC6_標準偏差','沈黙時間割合','最初の発話開始位置割合','発話時間割合']
BASE=['sentence','vocabulary']+[f'audio__{x}' for x in RAW_AUDIO]
TARGETS=(.05,.10,.175,.25,.40,.50); SEEDS=range(10); TOP_K=10

def read_csv(path):
 for enc in ('utf-8-sig','cp932'):
  try:
   with open(path,encoding=enc,newline='') as f:return list(csv.DictReader(f))
  except UnicodeDecodeError:pass
 raise ValueError(path)
def pid(name):return re.sub(r'_q\d+$','',Path(name).stem,flags=re.I)
def vlit(v):return '['+','.join(f'{float(x):.8f}' for x in v)+']'
def keep(node_id,seed,fraction):
 if fraction>=1:return True
 h=hashlib.blake2b(f'{seed}:{node_id}'.encode(),digest_size=8).digest()
 return int.from_bytes(h,'big')/2**64 < fraction
def model(c):return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=5000,random_state=42))

def rankings():
 raw=read_csv(ROOT/'0618_features.csv'); vec=np.load(ROOT/'20260803/hierarchy_retrieval_validation/query_embeddings.npz',allow_pickle=True)['vectors']
 conn=psycopg2.connect(host='localhost',user=os.getenv('PEROVSKITE_PG_USER','postgres'),password=os.environ['PEROVSKITE_PG_PASSWORD'],dbname='Perovskite_tree_db_20260807')
 conn.set_session(readonly=True,autocommit=True); out=[]
 try:
  with conn.cursor() as cur:
   cur.execute("SELECT count(*) FILTER(WHERE type='結果'),count(*) FROM hierarchy_nodes"); result_n,total=cur.fetchone()
   for i,(r,v) in enumerate(zip(raw,vec),1):
    literal=vlit(v);cur.execute("SELECT node_id,type,1-(embedding <=> %s::vector) FROM hierarchy_nodes ORDER BY embedding <=> %s::vector",(literal,literal))
    out.append((r['ファイル名'],cur.fetchall()))
    if i%20==0:print(f'ranking {i}/120',flush=True)
 finally:conn.close()
 return out,result_n,total

def features_for(rank,result_n,total,target,seed):
 non_n=total-result_n
 if target <= result_n/total:
  result_keep=target*non_n/(result_n*(1-target)); non_keep=1.
 else:
  result_keep=1.; non_keep=result_n*(1-target)/(target*non_n)
 grouped=defaultdict(list)
 for name,hits in rank:
  retained=[]; result_sims=[]; nonresult_sims=[]
  for node_id,typ,sim in hits:
   frac=result_keep if typ=='結果' else non_keep
   if keep(node_id,seed,frac):
    value=float(sim)
    if len(retained)<TOP_K:retained.append((typ,value))
    bucket=result_sims if typ=='結果' else nonresult_sims
    if len(bucket)<3:bucket.append(value)
   if len(retained)==TOP_K and len(result_sims)>=3 and len(nonresult_sims)>=3:break
  ratio=sum(t=='結果' for t,_ in retained)/len(retained)
  # 登録事前確率で割ったenrichment。0除算を避け、非結果とのodds比にする。
  eps=.5/TOP_K; q=min(max(ratio,eps),1-eps)
  enrichment=math.log((q/(1-q))/(target/(1-target)))
  stratified_similarity=float(np.mean(result_sims)-np.mean(nonresult_sims))
  grouped[pid(name)].append((ratio,enrichment,stratified_similarity))
 return {p:{'result_ratio':float(np.mean([x[0] for x in xs])),'result_enrichment':float(np.mean([x[1] for x in xs])),'stratified_similarity':float(np.mean([x[2] for x in xs]))} for p,xs in grouped.items()}

def participants(tree):
 raw=read_csv(ROOT/'0618_features.csv'); text={r['audio_file']:r for r in read_csv(ROOT/'20260803/audio_level_scores.csv')}; groups=defaultdict(list)
 for r in raw:
  name=r['ファイル名'];t=text[name];x={'true_label':t['true_label'],'sentence':float(t['sentence_difficulty_score']),'vocabulary':float(t['technical_vocabulary_score'])}
  x.update({f'audio__{a}':float(r[a]) for a in RAW_AUDIO});groups[pid(name)].append(x)
 out=[]
 for p,rs in sorted(groups.items()):
  x={'participant_id':p,'true_label':rs[0]['true_label']}
  for k in BASE:x[k]=float(np.mean([r[k] for r in rs]))
  x.update(tree[p]);out.append(x)
 return out

def inner(data,train,features,c):
 y=[];p=[]
 for held in train:
  tr=[i for i in train if i!=held];m=model(c);m.fit([[data[i][f] for f in features] for i in tr],[data[i]['true_label'] for i in tr]);y.append(data[held]['true_label']);p.append(m.predict([[data[held][f] for f in features]])[0])
 return f1_score(y,p,labels=LABELS,average='macro',zero_division=0),accuracy_score(y,p)
def nested(data,extra):
 # 感度分析では登録割合以外を固定するためC=0.1を全条件で共通使用する。
 features=BASE+([extra] if extra else []);pred=[]
 for held in range(len(data)):
  tr=[i for i in range(len(data)) if i!=held]
  m=model(.1);m.fit([[data[i][f] for f in features] for i in tr],[data[i]['true_label'] for i in tr]);pred.append(m.predict([[data[held][f] for f in features]])[0])
 return pred
def metrics(y,p):return {'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}

def main():
 rank,rn,total=rankings(); rows=[]; prediction_rows=[]
 # DBなし基準は登録割合に依存しないため1回だけ計算。
 base_data=participants(features_for(rank,rn,total,rn/total,0));truth=[r['true_label'] for r in base_data];base_pred=nested(base_data,None);base=metrics(truth,base_pred)
 for target in TARGETS:
  for seed in SEEDS:
   tree=features_for(rank,rn,total,target,seed);data=participants(tree);y=[r['true_label'] for r in data]
   for feature in ('result_ratio','result_enrichment','stratified_similarity'):
    p=nested(data,feature);m=metrics(y,p);vals=[r[feature] for r in data]
    rows.append({'target_registration_ratio':target,'seed':seed,'feature':feature,'feature_mean':np.mean(vals),'feature_std_between_participants':np.std(vals),'accuracy':m['accuracy'],'balanced_accuracy':m['balanced_accuracy'],'macro_f1':m['macro_f1'],'confusion_matrix':json.dumps(m['confusion_matrix'])})
    for d,pred in zip(data,p):prediction_rows.append({'target_registration_ratio':target,'seed':seed,'feature':feature,'participant_id':d['participant_id'],'true_label':d['true_label'],'prediction':pred,'correct':pred==d['true_label']})
 with (HERE/'registration_ratio_trials.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 with (HERE/'registration_ratio_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(prediction_rows[0]));w.writeheader();w.writerows(prediction_rows)
 summary=[]
 for target in TARGETS:
  for feature in ('result_ratio','result_enrichment','stratified_similarity'):
   rs=[r for r in rows if r['target_registration_ratio']==target and r['feature']==feature]
   summary.append({'target_registration_ratio':target,'feature':feature,'runs':len(rs),'retrieval_feature_mean':np.mean([r['feature_mean'] for r in rs]),'accuracy_mean':np.mean([r['accuracy'] for r in rs]),'accuracy_min':np.min([r['accuracy'] for r in rs]),'accuracy_max':np.max([r['accuracy'] for r in rs]),'macro_f1_mean':np.mean([r['macro_f1'] for r in rs])})
 with (HERE/'registration_ratio_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 output={'database':'Perovskite_tree_db_20260807','nodes':total,'result_nodes':rn,'actual_result_registration_ratio':rn/total,'simulation':'deterministic hash thinning, 10 seeds, global cosine top-10, result vs non-result corpus proportion varied; outer LOPO logistic regression C=0.1 fixed to isolate registration-ratio effect','no_tree_baseline':base,'summary':summary}
 (HERE/'registration_ratio_report.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(output,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
