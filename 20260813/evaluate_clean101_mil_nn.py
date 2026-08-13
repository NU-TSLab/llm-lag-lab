#!/usr/bin/env python3
"""101暫定クリーン回答だけを可変長bagとして用いる小規模MIL-NNのLOPO評価。"""
from __future__ import annotations
import csv, json, random, re
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
FEATURES=['MFCC7_標準偏差','0.5秒超ポーズ数','MFCC11_最小','MFCC6_標準偏差','沈黙時間割合','最初の発話開始位置割合','発話時間割合']
LABELS=['低','中','高']; L2I={x:i for i,x in enumerate(LABELS)}; SEEDS=(11,22,33,44,55)
torch.set_num_threads(1)
def read(p,e='utf-8-sig'):
 with open(p,encoding=e,newline='') as f:return list(csv.DictReader(f))
def pid(n):return re.sub(r'_q\d+.*$','',Path(n).stem,flags=re.I)
def load():
 use={r['audio_file'] for r in read(ROOT/'20260811/provisional_response_level_usable.csv')}; text={r['participant_id']:r for r in read(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv')};g={}
 for r in read(ROOT/'0618_features.csv'):
  if Path(r['ファイル名']).name in use:g.setdefault(pid(r['ファイル名']),[]).append(np.asarray([float(r[f]) for f in FEATURES],np.float32))
 d=[{'participant_id':p,'label':text[p]['true_label'],'x':np.stack(g[p])} for p in sorted(text)]
 assert sum(len(r['x']) for r in d)==101 and len(d)==20;return d
class MIL(torch.nn.Module):
 def __init__(self):super().__init__();self.enc=torch.nn.Sequential(torch.nn.Linear(7,4),torch.nn.ReLU());self.head=torch.nn.Linear(4,3)
 def one(self,x):return self.head(self.enc(x).mean(0))
def fit_predict(train,test,seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);flat=np.concatenate([r['x'] for r in train]);med=np.median(flat,0);scale=np.percentile(flat,75,0)-np.percentile(flat,25,0);scale=np.where(scale<1e-8,1.,scale)
 xs=[torch.tensor((r['x']-med)/scale,dtype=torch.float32) for r in train];xt=torch.tensor((test['x']-med)/scale,dtype=torch.float32);y=torch.tensor([L2I[r['label']] for r in train]);counts=torch.bincount(y,minlength=3).float();lossfn=torch.nn.CrossEntropyLoss(weight=len(y)/(3*counts));m=MIL();opt=torch.optim.AdamW(m.parameters(),lr=.01,weight_decay=.05);best=1e9;state=None;stale=0
 for epoch in range(600):
  m.train();opt.zero_grad();logits=torch.stack([m.one(x) for x in xs]);loss=lossfn(logits,y);loss.backward();opt.step();v=float(loss)
  if v<best-1e-5:best=v;state={k:z.detach().clone() for k,z in m.state_dict().items()};stale=0
  else:stale+=1
  if stale>=60 and epoch>=120:break
 m.load_state_dict(state);m.eval()
 with torch.no_grad():return torch.softmax(m.one(xt),0).numpy()
def met(rows,key):
 y=[r['true_label'] for r in rows];p=[r[key] for r in rows];return {'correct':sum(a==b for a,b in zip(y,p)),'total':20,'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def main():
 d=load();rows=[]
 for i,t in enumerate(d):
  tr=[r for j,r in enumerate(d) if i!=j];ps=np.mean([fit_predict(tr,t,s) for s in SEEDS],0);pred=LABELS[int(ps.argmax())];rows.append({'participant_id':t['participant_id'],'clean_response_count':len(t['x']),'true_label':t['label'],'prediction':pred,'correct':pred==t['label'],'p_low':ps[0],'p_mid':ps[1],'p_high':ps[2]});print('outer',i+1,'/20',flush=True)
 with (HERE/'clean101_mil_nn_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 report={'data':{'responses':101,'participants':20,'variable_bag_sizes':True},'protocol':'outer participant LOPO; only provisional-use responses retained on train and test sides; fold-local robust scaling; fixed MIL 7->4 ReLU->mean->3; five-seed probability ensemble','result':met(rows,'prediction')};(HERE/'clean101_mil_nn_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=float),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2,default=float))
if __name__=='__main__':main()
