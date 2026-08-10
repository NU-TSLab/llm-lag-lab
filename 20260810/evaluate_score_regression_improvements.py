#!/usr/bin/env python3
"""元テスト得点回帰と質問別内容特徴で、既知の失敗要因を除去してLOPO評価する。"""
from __future__ import annotations
import csv,json,math,re
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score,mean_absolute_error,mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;LABELS=['低','中','高']
AUDIO=['MFCC7_標準偏差','0.5秒超ポーズ数','MFCC11_最小','MFCC6_標準偏差','沈黙時間割合','最初の発話開始位置割合','発話時間割合']
# 各質問の独立した必須概念。正解ラベル・参加者得点を見ず、質問内容から事前定義。
CONCEPTS={
 1:[('低温','150℃','高温.*不要'),('薄','軽量','ナノ'),('コスト','安','量産','印刷','塗布'),('変換効率','光吸収','効率')],
 2:[('誘電率','有電率'),('電子.*正孔','電子.*ホール','自由電子'),('分離','再結合しにく'),('室温','低温')],
 3:[('電子輸送層','電子.*運','電子.*回収','電子.*移動'),('正孔輸送層','正孔.*運','ホール.*運','正孔.*移動'),('電荷','抽出','輸送')],
 4:[('水','水分','湿'),('メチルアンモニウム','親水','水素結合'),('反応','分解','構造.*変','劣化')],
 5:[('ヒステリシス','ヒステリス'),('電流.*電圧','I.V','曲線'),('順方向.*逆方向','一致しな','方向'),('イオン移動','測定','不安定')],
 6:[('スズ','錫','Sn'),('2価.*4価','二価.*四価','酸化'),('劣化','安定','効率.*低','自己ドーピング')],
}
UNCERT=('わからな','分からな','覚えてな','忘れ','すみません','自信','と思う','気がする','たぶん','多分')
def read(path,enc='utf-8-sig'):
 with open(path,encoding=enc,newline='') as f:return list(csv.DictReader(f))
def pid(name):return re.sub(r'_q\d+.*$','',Path(name).stem,flags=re.I)
def qno(name):return int(re.search(r'_q(\d+)',Path(name).stem,re.I).group(1))
def content_score(text,q):
 hits=sum(any(re.search(p,text,re.I) for p in group) for group in CONCEPTS[q]);return hits/len(CONCEPTS[q])
def label(score):return '低' if score<36 else '中' if score<56 else '高'
def load_data():
 corrected=read(HERE/'0618_features_human_corrected.csv');scores=read(ROOT/'score.csv','cp932');scoremap={r[list(r)[0]].strip():(float(r[list(r)[1]]),r[list(r)[2]].strip()) for r in scores}
 textres={r['participant_id']:r for r in read(HERE/'corrected_comprehension_results_Perovskite_db.csv')};groups=defaultdict(list)
 for r in corrected:groups[pid(r['ファイル名'])].append(r)
 out=[]
 for p,rs in sorted(groups.items()):
  rs=sorted(rs,key=lambda x:qno(x['ファイル名']));x={'participant_id':p,'test_score':scoremap[p][0],'true_label':scoremap[p][1],'sentence':float(textres[p]['sentence_score']),'vocabulary':float(textres[p]['vocabulary_score'])}
  cs=[];unc=[];length=[]
  for r in rs:
   q=qno(r['ファイル名']);t=r['文字起こしテキスト'];v=content_score(t,q);x[f'q{q}_concept']=v;cs.append(v);unc.append(sum(k in t for k in UNCERT));length.append(math.log1p(len(t)))
  x.update(concept_mean=np.mean(cs),concept_min=np.min(cs),concept_std=np.std(cs),uncertainty_mean=np.mean(unc),answer_length_mean=np.mean(length),answer_length_std=np.std(length),answered_ratio=np.mean([len(r['文字起こしテキスト'])>=15 and not re.fullmatch(r'.*(わからない|分からない|覚えてない|忘れました).*',r['文字起こしテキスト']) for r in rs]))
  for f in AUDIO:x['audio__'+f]=float(np.mean([float(r[f]) for r in rs]))
  out.append(x)
 assert len(out)==20;return out

FEATURES={
 '回帰_文章語彙':['sentence','vocabulary'],
 '回帰_内容要約':['concept_mean','concept_min','concept_std','uncertainty_mean','answer_length_mean','answered_ratio'],
 '回帰_質問別内容':[f'q{i}_concept' for i in range(1,7)]+['uncertainty_mean','answer_length_mean','answered_ratio'],
 '回帰_内容＋文章語彙':['concept_mean','concept_min','concept_std','uncertainty_mean','answer_length_mean','answered_ratio','sentence','vocabulary'],
 '回帰_内容＋音声2':['concept_mean','concept_min','concept_std','uncertainty_mean','answer_length_mean','answered_ratio','audio__0.5秒超ポーズ数','audio__最初の発話開始位置割合'],
 '回帰_内容＋文章語彙＋音声2':['concept_mean','concept_min','concept_std','uncertainty_mean','answer_length_mean','answered_ratio','sentence','vocabulary','audio__0.5秒超ポーズ数','audio__最初の発話開始位置割合'],
}
ALPHAS=(.1,1.,10.,100.)
def model(alpha):return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),Ridge(alpha=alpha))
def choose(data,train,features):
 best=None
 for a in ALPHAS:
  y=[];p=[]
  for held in train:
   tr=[i for i in train if i!=held];m=model(a);m.fit([[data[i][f] for f in features] for i in tr],[data[i]['test_score'] for i in tr]);y.append(data[held]['test_score']);p.append(float(m.predict([[data[held][f] for f in features]])[0]))
  mae=mean_absolute_error(y,p);cls=f1_score([label(v) for v in y],[label(v) for v in p],labels=LABELS,average='macro',zero_division=0);key=(-mae,cls,-abs(math.log10(a)-1))
  if best is None or key>best[0]:best=(key,a,mae,cls)
 return best[1:]
def nested(data,name,features):
 rows=[]
 for held,test in enumerate(data):
  tr=[i for i in range(len(data)) if i!=held];alpha,inner_mae,inner_f1=choose(data,tr,features);m=model(alpha);m.fit([[data[i][f] for f in features] for i in tr],[data[i]['test_score'] for i in tr]);score=float(m.predict([[test[f] for f in features]])[0]);pred=label(score)
  rows.append({'method':name,'participant_id':test['participant_id'],'true_score':test['test_score'],'predicted_score':score,'absolute_error':abs(score-test['test_score']),'true_label':test['true_label'],'prediction':pred,'correct':pred==test['true_label'],'selected_alpha':alpha,'inner_mae':inner_mae,'inner_macro_f1':inner_f1})
 return rows
def metrics(rows):
 y=[r['true_label'] for r in rows];p=[r['prediction'] for r in rows];ys=[r['true_score'] for r in rows];ps=[r['predicted_score'] for r in rows]
 return {'correct':sum(a==b for a,b in zip(y,p)),'accuracy':accuracy_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),'score_mae':mean_absolute_error(ys,ps),'score_rmse':mean_squared_error(ys,ps)**.5,'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def main():
 data=load_data();results={n:nested(data,n,f) for n,f in FEATURES.items()};rows=[r for v in results.values() for r in v]
 with (HERE/'score_regression_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 report={'protocol':'corrected human transcripts; fixed score boundaries <36 low, 36-<56 mid, >=56 high; outer LOPO; inner LOPO selects Ridge alpha by score MAE; concept rules defined from six questions without participant labels','feature_sets':FEATURES,'results':{n:metrics(v) for n,v in results.items()}}
 (HERE/'score_regression_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=float),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2,default=float))
if __name__=='__main__':main()
