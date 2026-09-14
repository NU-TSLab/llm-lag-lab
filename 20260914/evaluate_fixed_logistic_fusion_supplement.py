from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path('/home/ts-lab/LLM/LLM_Main');sys.path.insert(0,str(ROOT/'20260914'))
import evaluate_text_comprehensive_audio_fusion as e
from search_audio_feature_combinations import load_data,LABEL_ORDER
OUT=ROOT/'20260914'/'text_comprehensive_audio_fusion'

def choose_text(T,y,tr):
 best=None
 for c in e.CS:
  p=e.inner_predictions(T,None,y,tr,'text',0,'lr',c);m=e.met(y[tr],p.argmax(1));q=(e.key(m),c,m)
  if best is None or q[0]>best[0]:best=q
 return best[1:]
def choose_early(T,A,y,tr):
 best=None
 for k in e.KS:
  for c in e.CS:
   p=e.inner_predictions(T,A,y,tr,'early',k,'lr',c);m=e.met(y[tr],p.argmax(1));q=(e.key(m,k),k,c,m)
   if best is None or q[0]>best[0]:best=q
 return best[1:]
def run(T,A,y,mode):
 ps=[];rows=[]
 for test in range(len(y)):
  tr=[i for i in range(len(y)) if i!=test]
  if mode=='text':
   c,im=choose_text(T,y,tr);x,z=e.prep(T.iloc[tr],T.iloc[[test]]);m=e.model('lr',c).fit(x,y[tr]);p=int(m.predict(z)[0]);par=f'C={c}';sel=''
  else:
   k,c,im=choose_early(T,A,y,tr);aa,ab,n=e.select_audio(A.iloc[tr],y[tr],k,A.iloc[[test]]);tt,tb=e.prep(T.iloc[tr],T.iloc[[test]]);m=e.model('lr',c).fit(np.c_[tt,aa],y[tr]);p=int(m.predict(np.c_[tb,ab])[0]);par=f'C={c},k={k}';sel=';'.join(n)
  ps.append(p);rows.append({'test_index':test,'parameters':par,'selected_audio_features':sel,'inner_macro_f1':im['macro_f1'],'true':int(y[test]),'pred':p});print(mode,test+1,'/20',flush=True)
 return np.array(ps),rows
def main():
 ids,y,mats,_=load_data();t=pd.read_csv(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv',encoding='utf-8-sig').set_index('participant_id');T=t.loc[ids,['sentence_score','vocabulary_score']].reset_index(drop=True);A=mats['回答6件の中央値'].reset_index(drop=True)
 out=[];details=[];pred=pd.DataFrame({'participant_id':ids,'true_label':[LABEL_ORDER[i] for i in y]})
 for name,mode,x in [('従来テキスト固定LR','text',None),('テキスト＋音声中央値・固定LR早期融合','early',A)]:
  p,r=run(T,x,y,mode);out.append({'method':name,**e.met(y,p)});pred[name]=[LABEL_ORDER[i] for i in p]
  for z in r:z['method']=name;z['participant_id']=ids[z['test_index']]
  details+=r
 pd.DataFrame(out).to_csv(OUT/'fixed_logistic_supplement_summary.csv',index=False,encoding='utf-8-sig');pred.to_csv(OUT/'fixed_logistic_supplement_predictions.csv',index=False,encoding='utf-8-sig');pd.DataFrame(details).to_csv(OUT/'fixed_logistic_supplement_folds.csv',index=False,encoding='utf-8-sig');print(pd.DataFrame(out).to_string(index=False))
if __name__=='__main__':main()
