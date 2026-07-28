import itertools,pandas as pd,numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut
from train_audio_classifier import RAW_FEATURE_COLUMNS,FEATURE_COLUMNS,participant_id_from_filename,read_score_csv
from pathlib import Path
raw=pd.read_csv('0618_features.csv',encoding='utf-8-sig');num=raw[RAW_FEATURE_COLUMNS].apply(pd.to_numeric,errors='coerce');num.insert(0,'participant_id',raw['ファイル名'].map(participant_id_from_filename));data=num.groupby('participant_id',as_index=False)[RAW_FEATURE_COLUMNS].mean().rename(columns=dict(zip(RAW_FEATURE_COLUMNS,FEATURE_COLUMNS))).merge(read_score_csv(Path('score.csv')),on='participant_id');y=data.score_cluster.to_numpy();groups=data.participant_id.to_numpy();outer=LeaveOneGroupOut();configs=[(cols,C) for size in [1,2] for cols in itertools.combinations(FEATURE_COLUMNS,size) for C in [.01,.1,1.0]];pred=np.empty(len(y),dtype=object);chosen=[]
def model(C):return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=C,max_iter=5000,class_weight='balanced',solver='lbfgs',random_state=42))
for fold,(otr,ote) in enumerate(outer.split(data,y,groups),1):
 best=None
 # inner LOPO only on outer-training participants
 for cols,C in configs:
  inner_data=data.iloc[otr];iy=y[otr];ig=groups[otr];ip=np.empty(len(iy),dtype=object)
  for itr,ite in LeaveOneGroupOut().split(inner_data,iy,ig):
   m=model(C);m.fit(inner_data.iloc[itr][list(cols)],iy[itr]);ip[ite]=m.predict(inner_data.iloc[ite][list(cols)])
  correct=int((ip==iy).sum());key=(correct,-len(cols),-abs(np.log10(C)+1))
  if best is None or key>best[0]:best=(key,cols,C,correct)
 _,cols,C,inner_correct=best;m=model(C);m.fit(data.iloc[otr][list(cols)],y[otr]);pred[ote]=m.predict(data.iloc[ote][list(cols)]);chosen.append({'participant_id':groups[ote][0],'true_label':y[ote][0],'prediction':pred[ote][0],'correct':pred[ote][0]==y[ote][0],'features':'|'.join(cols),'C':C,'inner_correct':inner_correct,'inner_total':len(otr)});print(f'{fold}/20 {groups[ote][0]} {pred[ote][0]} config={cols},C={C},inner={inner_correct}/19')
out=pd.DataFrame(chosen);out.to_csv('audio_nested_lopo_results.csv',index=False,encoding='utf-8-sig');print('NESTED',int(out.correct.sum()),'/',len(out),out.correct.mean());print(out.features.value_counts())
