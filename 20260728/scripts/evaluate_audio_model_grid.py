from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import itertools,pandas as pd,numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut
from train_audio_classifier import RAW_FEATURE_COLUMNS,FEATURE_COLUMNS,participant_id_from_filename,read_score_csv
raw=pd.read_csv('0618_features.csv',encoding='utf-8-sig');num=raw[RAW_FEATURE_COLUMNS].apply(pd.to_numeric,errors='coerce');num.insert(0,'participant_id',raw['ファイル名'].map(participant_id_from_filename));agg=num.groupby('participant_id',as_index=False)[RAW_FEATURE_COLUMNS].mean().rename(columns=dict(zip(RAW_FEATURE_COLUMNS,FEATURE_COLUMNS)));data=agg.merge(read_score_csv(__import__('pathlib').Path('score.csv')),on='participant_id');y=data.score_cluster.to_numpy();groups=data.participant_id.to_numpy();logo=LeaveOneGroupOut();rows=[]
for size in range(1,len(FEATURE_COLUMNS)+1):
 for cols in itertools.combinations(FEATURE_COLUMNS,size):
  X=data[list(cols)]
  for C in [.01,.1,1,10,100]:
   for cw in [None,'balanced']:
    pred=np.empty(len(y),dtype=object)
    for tr,te in logo.split(X,y,groups):
     m=make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=C,max_iter=5000,class_weight=cw,solver='lbfgs',random_state=42));m.fit(X.iloc[tr],y[tr]);pred[te]=m.predict(X.iloc[te])
    rows.append({'features':'|'.join(cols),'n_features':size,'C':C,'class_weight':str(cw),'correct':int((pred==y).sum()),'accuracy':float((pred==y).mean()),'predictions':'|'.join(pred)})
out=pd.DataFrame(rows).sort_values(['accuracy','n_features','C'],ascending=[False,True,True]);out.to_csv('audio_model_grid_experiments.csv',index=False,encoding='utf-8-sig');print(out.head(40).to_string(index=False))
