#!/usr/bin/env python3
"""120回答の7音響特徴を6回答/参加者のbagとして学習する小規模MIL-NN。"""
from __future__ import annotations
import csv,json,re,random
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
FEATURES=['MFCC7_標準偏差','0.5秒超ポーズ数','MFCC11_最小','MFCC6_標準偏差','沈黙時間割合','最初の発話開始位置割合','発話時間割合']
LABELS=['低','中','高'];L2I={x:i for i,x in enumerate(LABELS)};SEEDS=(11,22,33,44,55)
torch.set_num_threads(1)
def read(p,e='utf-8-sig'):
 with open(p,encoding=e,newline='') as f:return list(csv.DictReader(f))
def pid(name):return re.sub(r'_q\d+.*$','',Path(name).stem,flags=re.I)
def qno(name):return int(re.search(r'_q(\d+)',Path(name).stem,re.I).group(1))
def load():
 score=read(ROOT/'score.csv','cp932');labs={r[list(r)[0]].strip():r[list(r)[2]].strip() for r in score};points={r[list(r)[0]].strip():float(r[list(r)[1]]) for r in score};g={}
 for r in read(ROOT/'0618_features.csv'):g.setdefault(pid(r['ファイル名']),[]).append(r)
 data=[]
 for p,rs in sorted(g.items()):
  rs=sorted(rs,key=lambda r:qno(r['ファイル名']));x=np.asarray([[float(r[f]) for f in FEATURES] for r in rs],np.float32)
  assert x.shape==(6,7) and np.isfinite(x).all();data.append({'participant_id':p,'test_score':points[p],'label':labs[p],'x':x})
 assert len(data)==20
 return data
class MIL(torch.nn.Module):
 def __init__(self):
  super().__init__();self.encoder=torch.nn.Sequential(torch.nn.Linear(7,4),torch.nn.ReLU());self.classifier=torch.nn.Linear(4,3)
 def forward(self,x):return self.classifier(self.encoder(x).mean(dim=1))
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def scale_fit(train):
 flat=np.concatenate([r['x'] for r in train]);med=np.median(flat,0);q1=np.percentile(flat,25,axis=0);q3=np.percentile(flat,75,axis=0);scale=q3-q1;scale=np.where(scale<1e-8,1.,scale);return med.astype(np.float32),scale.astype(np.float32)
def tx(rows,med,scale):return torch.tensor(np.stack([(r['x']-med)/scale for r in rows]),dtype=torch.float32)
def train_predict(train,test,seed):
 seed_all(seed);med,scale=scale_fit(train);x=tx(train,med,scale);xt=tx([test],med,scale);y=torch.tensor([L2I[r['label']] for r in train]);counts=torch.bincount(y,minlength=3).float();weights=len(y)/(3*counts)
 model=MIL();opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.05);lossfn=torch.nn.CrossEntropyLoss(weight=weights)
 best=float('inf');state=None;stale=0;epochs=0
 for epoch in range(600):
  model.train();opt.zero_grad();loss=lossfn(model(x),y);loss.backward();opt.step();v=float(loss)
  if v<best-1e-5:best=v;state={k:t.detach().clone() for k,t in model.state_dict().items()};stale=0
  else:stale+=1
  epochs=epoch+1
  if stale>=60 and epoch>=120:break
 model.load_state_dict(state);model.eval()
 with torch.no_grad():prob=torch.softmax(model(xt),1)[0].numpy();train_pred=model(x).argmax(1).numpy()
 return prob,epochs,float((train_pred==y.numpy()).mean())
def logistic_predict(train,test):
 # 現行と公平に比較するため、各参加者の6回答平均を7入力とする。
 x=np.stack([r['x'].mean(0) for r in train]);y=[r['label'] for r in train];xt=test['x'].mean(0)[None,:]
 m=make_pipeline(RobustScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=4000,random_state=42));m.fit(x,y);raw=m.predict_proba(xt)[0];p=np.zeros(3)
 for i,c in enumerate(m.classes_):p[LABELS.index(c)]=raw[i]
 return p
def metrics(rows,key):
 y=[r['true_label'] for r in rows];p=[r[key] for r in rows];return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(y),'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),'per_class_recall':{l:sum(a==l and b==l for a,b in zip(y,p))/sum(a==l for a in y) for l in LABELS},'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def main():
 HERE.mkdir(exist_ok=True);data=load();rows=[];seed_rows=[]
 for held,test in enumerate(data):
  train=[r for i,r in enumerate(data) if i!=held];probs=[];epochs=[];trainacc=[]
  for s in SEEDS:
   p,e,a=train_predict(train,test,s);probs.append(p);epochs.append(e);trainacc.append(a);seed_rows.append({'participant_id':test['participant_id'],'true_label':test['label'],'seed':s,'prediction':LABELS[int(np.argmax(p))],'p_low':p[0],'p_mid':p[1],'p_high':p[2],'epochs':e,'train_accuracy':a})
  p=np.mean(probs,0);lp=logistic_predict(train,test)
  rows.append({'participant_id':test['participant_id'],'test_score':test['test_score'],'true_label':test['label'],'mil_nn_prediction':LABELS[int(np.argmax(p))],'mil_nn_correct':LABELS[int(np.argmax(p))]==test['label'],'mil_p_low':p[0],'mil_p_mid':p[1],'mil_p_high':p[2],'mil_seed_agreement':max(CounterLike([LABELS[int(np.argmax(z))] for z in probs]).values())/len(SEEDS),'mean_epochs':np.mean(epochs),'mean_training_accuracy':np.mean(trainacc),'logistic_prediction':LABELS[int(np.argmax(lp))],'logistic_correct':LABELS[int(np.argmax(lp))]==test['label'],'logistic_p_low':lp[0],'logistic_p_mid':lp[1],'logistic_p_high':lp[2]})
  print(f'LOPO {held+1}/20',flush=True)
 with (HERE/'mil_nn_lopo_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 with (HERE/'mil_nn_seed_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(seed_rows[0]));w.writeheader();w.writerows(seed_rows)
 report={'data':{'responses':120,'participants':20,'bags':20,'responses_per_bag':6,'features':FEATURES,'labels':dict(CounterLike(r['label'] for r in data))},'protocol':'outer participant LOPO; test participant all 6 responses excluded; fold-local robust scaling; fixed priori MIL 7->4 ReLU->mean pooling->3; AdamW; five-seed probability ensemble','important_note':'120 inputs are used, but independent supervised units remain 20 participant bags. Individual responses are not assigned independent participant labels in the loss.','results':{'mil_nn':metrics(rows,'mil_nn_prediction'),'multinomial_logistic_same7':metrics(rows,'logistic_prediction')},'stability':{'seeds':list(SEEDS),'mean_seed_agreement':float(np.mean([r['mil_seed_agreement'] for r in rows])),'mean_training_accuracy':float(np.mean([r['mean_training_accuracy'] for r in rows]))}}
 (HERE/'mil_nn_evaluation_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=float),encoding='utf-8');plot(report);print(json.dumps(report,ensure_ascii=False,indent=2,default=float))
def CounterLike(xs):
 d={}
 for x in xs:d[x]=d.get(x,0)+1
 return d
def plot(report):
 plt.rcParams['font.family']='Noto Sans CJK JP';fig,axes=plt.subplots(1,2,figsize=(9,4))
 for ax,(title,m) in zip(axes,[('MIL型NN',report['results']['mil_nn']),('多項ロジスティック回帰',report['results']['multinomial_logistic_same7'])]):
  cm=np.asarray(m['confusion_matrix']);ax.imshow(cm,cmap='Blues',vmin=0,vmax=max(1,cm.max()))
  for i in range(3):
   for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=13)
  ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS);ax.set_xlabel('推定');ax.set_ylabel('正解');ax.set_title(f"{title}\nAccuracy {m['accuracy']*100:.0f}% / Macro-F1 {m['macro_f1']:.3f}")
 fig.tight_layout();fig.savefig(HERE/'mil_nn_vs_logistic_confusion.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
