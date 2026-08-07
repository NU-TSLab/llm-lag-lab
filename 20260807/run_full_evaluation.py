#!/usr/bin/env python3
"""指定5方式の再現、改善版Tree検索、完全ネストLOPO改善探索を一括実行する。"""
from __future__ import annotations
import csv,json,math,os,re
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np, psycopg2
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score,precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
LABELS=['低','中','高']; TOP_K=10
RAW_AUDIO=['MFCC7_標準偏差','0.5秒超ポーズ数','MFCC11_最小','MFCC6_標準偏差','沈黙時間割合','最初の発話開始位置割合','発話時間割合']
AUDIO=[f'audio__{x}' for x in RAW_AUDIO]
TYPES=['概要','目的','背景','原理','材料','作製','手法','実験条件','評価','結果','考察','課題','制約','参考文献','専門詳細']
HIER=['L0_ratio','L1_ratio','L2_ratio','mean_level','level_entropy','max_similarity','mean_similarity','similarity_std','similarity_gap']+[f'type_{x}_ratio' for x in TYPES]
FEATURE_SETS={
 'ML_文章のみ':['sentence'], 'ML_語彙のみ':['vocabulary'], 'ML_音声7のみ':AUDIO,
 'ML_文章語彙':['sentence','vocabulary'], 'ML_文章語彙音声7':['sentence','vocabulary']+AUDIO,
 'ML_文章語彙音声2結果':['sentence','vocabulary','audio__0.5秒超ポーズ数','audio__最初の発話開始位置割合','type_結果_ratio'],
 'ML_文章語彙音声7階層核':['sentence','vocabulary']+AUDIO+['type_結果_ratio','L2_ratio','level_entropy','similarity_gap'],
}

def read_csv(path):
 for enc in ('utf-8-sig','cp932'):
  try:
   with open(path,encoding=enc,newline='') as f:return list(csv.DictReader(f))
  except UnicodeDecodeError:pass
 raise ValueError(path)
def pid(name):return re.sub(r'_q\d+$','',Path(name).stem,flags=re.I)
def vlit(v):return '['+','.join(f'{float(x):.8f}' for x in v)+']'

def extract_tree():
 raw=read_csv(ROOT/'0618_features.csv'); cache=np.load(ROOT/'20260803/hierarchy_retrieval_validation/query_embeddings.npz',allow_pickle=True)
 vectors=cache['vectors']; out=[]
 conn=psycopg2.connect(host='localhost',user=os.getenv('PEROVSKITE_PG_USER','postgres'),password=os.environ['PEROVSKITE_PG_PASSWORD'],dbname='Perovskite_tree_db_20260807')
 conn.set_session(readonly=True,autocommit=True)
 try:
  with conn.cursor() as cur:
   for i,(r,v) in enumerate(zip(raw,vectors),1):
    literal=vlit(v);cur.execute('SELECT level,type,1-(embedding <=> %s::vector) FROM hierarchy_nodes ORDER BY embedding <=> %s::vector LIMIT %s',(literal,literal,TOP_K));hits=cur.fetchall()
    levels=Counter(int(x[0]) for x in hits);types=Counter(str(x[1]) for x in hits);s=np.array([float(x[2]) for x in hits]);n=len(hits)
    x={'audio_file':r['ファイル名'],'participant_id':pid(r['ファイル名'])}
    for level in range(3):x[f'L{level}_ratio']=levels[level]/n
    x['mean_level']=sum(k*v for k,v in levels.items())/n;x['level_entropy']=-sum((v/n)*math.log2(v/n) for v in levels.values() if v)
    x.update(max_similarity=float(s.max()),mean_similarity=float(s.mean()),similarity_std=float(s.std()),similarity_gap=float(s[0]-s[-1]))
    for t in TYPES:x[f'type_{t}_ratio']=types[t]/n
    out.append(x)
    if i%20==0:print(f'retrieval {i}/120',flush=True)
 finally:conn.close()
 with open(HERE/'tree_v2_answer_features.csv','w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 return out

def prepare(tree):
 raw=read_csv(ROOT/'0618_features.csv');text={r['audio_file']:r for r in read_csv(ROOT/'20260803/audio_level_scores.csv')};hier={r['audio_file']:r for r in tree};groups=defaultdict(list)
 for r in raw:
  name=r['ファイル名'];t=text[name];h=hier[name];x={'true_label':t['true_label'],'sentence':float(t['sentence_difficulty_score']),'vocabulary':float(t['technical_vocabulary_score']),'audio_score':float(t['audio_feature_score'])}
  x.update({f'audio__{a}':float(r[a]) for a in RAW_AUDIO});x.update({k:float(h[k]) for k in HIER});groups[pid(name)].append(x)
 out=[]
 for participant,rows in sorted(groups.items()):
  x={'participant_id':participant,'true_label':rows[0]['true_label']}
  for key in ['sentence','vocabulary','audio_score']+AUDIO+HIER:x[key]=sum(r[key] for r in rows)/len(rows)
  out.append(x)
 with open(HERE/'participant_features_v2.csv','w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 return out

def threshold(score,lo,hi):return '低' if score<=lo else '中' if score<=hi else '高'
def baseline(data):
 rows=[]
 for r in data:
  lang=.7*r['sentence']+.3*r['vocabulary'];fusion=.5*lang+.5*r['audio_score']
  x={'participant_id':r['participant_id'],'true_label':r['true_label'],
   '文章難易度のみ':threshold(r['sentence'],1.4,1.7),'専門語彙難易度のみ':threshold(r['vocabulary'],1.3,1.7),
   '音声情報のみ':LABELS[int(round(r['audio_score']))-1],
   '文章難易度＋専門語彙難易度':threshold(lang,1.6,1.7),
   '文章難易度＋専門語彙難易度＋音声情報':threshold(fusion,1.3,2.2)};rows.append(x)
 with open(HERE/'baseline_5methods_predictions.csv','w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 return rows

def metrics(y,p):
 pr,rc,f1,sup=precision_recall_fscore_support(y,p,labels=LABELS,zero_division=0)
 return {'correct':int(sum(a==b for a,b in zip(y,p))),'total':len(y),'accuracy':accuracy_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),'per_class':{l:{'precision':pr[i],'recall':rc[i],'f1':f1[i],'support':int(sup[i])}for i,l in enumerate(LABELS)},'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}

def model_specs():
 specs=[]
 for c in (.01,.1,1.):specs.append((f'logreg_C{c}',lambda c=c:make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=5000,random_state=42))))
 for c in (.01,.1,1.):specs.append((f'linear_svc_C{c}',lambda c=c:make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),SVC(C=c,kernel='linear',class_weight='balanced',random_state=42))))
 for c in (.1,1.,10.):specs.append((f'rbf_svc_C{c}',lambda c=c:make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),SVC(C=c,kernel='rbf',class_weight='balanced',random_state=42))))
 for k in (3,5,7):specs.append((f'knn{k}',lambda k=k:make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),KNeighborsClassifier(n_neighbors=k,weights='distance'))))
 return specs

def inner(data,train_idx,features,factory):
 truth=[];pred=[]
 for held in train_idx:
  inner_train=[i for i in train_idx if i!=held];m=factory();m.fit([[data[i][f]for f in features]for i in inner_train],[data[i]['true_label']for i in inner_train]);truth.append(data[held]['true_label']);pred.append(m.predict([[data[held][f]for f in features]])[0])
 return f1_score(truth,pred,labels=LABELS,average='macro',zero_division=0),accuracy_score(truth,pred)

def nested(data):
 specs=model_specs();results={name:[]for name in FEATURE_SETS};results['AUTO_全候補内側選択']=[]
 for outer,test in enumerate(data):
  train=[i for i in range(len(data))if i!=outer];best_all=None
  for setname,features in FEATURE_SETS.items():
   best=None
   for modelname,factory in specs:
    mf1,acc=inner(data,train,features,factory);key=(mf1,acc,-len(features),modelname)
    if best is None or key>best[0]:best=(key,modelname,factory,mf1,acc)
   _,modelname,factory,mf1,acc=best;m=factory();m.fit([[data[i][f]for f in features]for i in train],[data[i]['true_label']for i in train]);prediction=m.predict([[test[f]for f in features]])[0]
   row={'method':setname,'participant_id':test['participant_id'],'true_label':test['true_label'],'prediction':prediction,'correct':prediction==test['true_label'],'selected_model':modelname,'selected_feature_set':setname,'inner_macro_f1':mf1,'inner_accuracy':acc};results[setname].append(row)
   overall=(mf1,acc,-len(features),setname,modelname,factory,features)
   if best_all is None or overall[:5]>best_all[:5]:best_all=overall
  mf1,acc,_,setname,modelname,factory,features=best_all;m=factory();m.fit([[data[i][f]for f in features]for i in train],[data[i]['true_label']for i in train]);prediction=m.predict([[test[f]for f in features]])[0]
  results['AUTO_全候補内側選択'].append({'method':'AUTO_全候補内側選択','participant_id':test['participant_id'],'true_label':test['true_label'],'prediction':prediction,'correct':prediction==test['true_label'],'selected_model':modelname,'selected_feature_set':setname,'inner_macro_f1':mf1,'inner_accuracy':acc})
  print(f'nested outer {outer+1}/20',flush=True)
 rows=[r for v in results.values()for r in v]
 with open(HERE/'nested_improvement_predictions.csv','w',encoding='utf-8-sig',newline='')as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 return results

def main():
 data=prepare(extract_tree());base=baseline(data);truth=[r['true_label']for r in base]
 base_report={k:metrics(truth,[r[k]for r in base])for k in list(base[0])[2:]}
 nested_results=nested(data);nested_report={k:metrics([r['true_label']for r in v],[r['prediction']for r in v])for k,v in nested_results.items()}
 output={'evaluation_population':'20 participants: low=7, mid=6, high=7','baseline_5methods':base_report,'nested_improvement_trials':nested_report}
 (HERE/'full_evaluation_report.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,default=float),encoding='utf-8');print(json.dumps(output,ensure_ascii=False,indent=2,default=float))
if __name__=='__main__':main()
