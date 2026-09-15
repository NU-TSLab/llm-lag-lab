#!/usr/bin/env python3
"""Run semantic text, speaker-relative acoustic, and SSL embedding evaluations."""
from __future__ import annotations
from pathlib import Path
import json,re,warnings
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest,f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler,StandardScaler,normalize

ROOT=Path(__file__).resolve().parent.parent; BASE=Path(__file__).resolve().parent/'steps1_to3_results'
LABELS=np.array(['低','中','高']);CS=(.03,.1,.3,1.);ALPHAS=np.linspace(0,1,11)
REF={
1:'ペロブスカイト太陽電池は低温の溶液塗布で製造でき、薄く軽量で柔軟、低コストで設置場所を広げられる。',
2:'光で電子と正孔が生じ、高い誘電率が引力を弱めるため、室温でもエキシトンが自由電荷へ分離しやすい。',
3:'ETLは電子を選択的に抽出して電極へ運び、HTLは正孔を選択的に抽出して反対の電極へ運び、再結合を抑える。',
4:'親水性成分が水分と反応または水素結合し、結晶構造が崩壊・分解して発電性能が低下する。',
5:'電圧を順方向と逆方向に掃引したとき電流電圧特性が一致せず、測定方向や履歴に依存する現象である。',
6:'鉛をスズに置換すると毒性を下げられるが、スズ二価が四価へ酸化しやすく、欠陥や自己ドーピングが増えて安定性・性能が低下する。'}
QUESTION={1:'シリコン太陽電池と比べたメリット',2:'室温で電子と正孔が分離できる理由',3:'ETLとHTLの役割',4:'水に弱い理由',5:'ヒステリシス現象',6:'スズ採用の技術的弱点'}
CONCEPT={
1:[r'低温|150度|百五十度',r'塗布|印刷|溶液',r'薄|ナノメートル',r'軽|柔軟|曲げ|半透明',r'低コスト|安価|費用'],
2:[r'光.*(電子|正孔)|励起',r'誘電率|有電率',r'電子.*正孔.*(分離|分か)',r'エキシトン',r'再結合.*(しにく|抑)'],
3:[r'ETL.*電子|電子輸送層.*電子',r'HTL.*(正孔|ホール)|正孔輸送層.*(正孔|ホール)',r'抽出|取り出|運|輸送',r'再結合.*(抑|防)'],
4:[r'親水|水.*(吸|結び|反応|水素結合)',r'結晶.*(崩|壊|変化)',r'分解',r'性能.*(低下|落)|発電.*できなく'],
5:[r'順方向|逆方向|往路|復路',r'I.?V|電流.?電圧',r'一致しない|異なる|ずれ',r'履歴|掃引|スキャン',r'イオン.*移動'],
6:[r'スズ|Sn',r'酸化',r'二価|Sn2',r'四価|Sn4',r'欠陥|自己ドーピング',r'安定性.*(低|悪)|性能.*(低下|悪)']}
MIS={1:[r'変換効率が必ず.*高'],2:[r'熱伝導|蓄熱|熱だけ'],3:[r'ETL.*正孔.*HTL.*電子'],4:[r'水素分解'],5:[r'光を蓄'],6:[r'スズ.*酸化しにく']}
NOANSWER=re.compile(r'分かりません|わかりません|覚えていません|覚えてない|忘れました|知らない|ありません')

def metric(y,p):
 pred=LABELS[p.argmax(1)];return {'accuracy':float(accuracy_score(y,pred)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,labels=LABELS,average='macro',zero_division=0)),'correct':int(np.sum(y==pred)),'total':len(y),'confusion_matrix':confusion_matrix(y,pred,labels=LABELS).tolist()}
def align(m,x):
 raw=m.predict_proba(x);o=np.zeros((len(x),3))
 for j,c in enumerate(m.classes_):o[:,np.where(LABELS==c)[0][0]]=raw[:,j]
 return o
def participant_metric(df,p):
 z=[]
 for pid,g in df.groupby('participant_id'):
  q=p[g.index].mean(0);z.append((g.true_label.iloc[0],q))
 return metric(np.array([x[0] for x in z]),np.stack([x[1] for x in z]))
def make_model(c,k=None,pca=None):
 steps=[SimpleImputer(strategy='median'),RobustScaler()]
 if k is not None:steps.append(SelectKBest(f_classif,k=k))
 if pca is not None:steps.extend([StandardScaler(),PCA(n_components=pca,whiten=True,random_state=42,svd_solver='randomized',iterated_power=2)])
 steps.append(LogisticRegression(C=c,class_weight='balanced',max_iter=5000,random_state=42));return make_pipeline(*steps)
def inner_oof(df,X,c,k=None,pca=None):
 out=np.zeros((len(df),3))
 for pid in sorted(df.participant_id.unique()):
  tr=df.participant_id.ne(pid);va=~tr;m=make_model(c,k,pca).fit(X[tr],df.true_label[tr]);out[va]=align(m,X[va])
 return out
def tune(df,X,ks=(None,),pcas=(None,)):
 best=None
 for k in ks:
  for d in pcas:
   if d is not None and d>=min(len(df)-1,X.shape[1]+1):continue
   for c in CS:
    p=inner_oof(df,X,c,k,d);m=metric(df.true_label.to_numpy(),p);key=(m['macro_f1'],m['balanced_accuracy'],m['accuracy'],-(k or d or X.shape[1]),-abs(np.log10(c)+1))
    if best is None or key>best[0]:best=(key,c,k,d,p,m)
 return best[1:]
def outer_eval(df,X,ks=(None,),pcas=(None,)):
 out=np.zeros((len(df),3));fold=[]
 for pid in sorted(df.participant_id.unique()):
  tr=df.participant_id.ne(pid);te=~tr;c,k,d,p,m=tune(df[tr].reset_index(drop=True),X[tr],ks,pcas)
  mod=make_model(c,k,d).fit(X[tr],df.true_label[tr]);out[te]=align(mod,X[te]);fold.append({'participant_id':pid,'C':c,'k':k,'pca':d,'inner_macro_f1':m['macro_f1']})
 return out,fold
def outer_audio_fusion(df,textX,audioX,aks=(None,),apcas=(None,)):
 po=np.zeros((len(df),3));ptout=np.zeros_like(po);paout=np.zeros_like(po);fold=[]
 for pid in sorted(df.participant_id.unique()):
  tr=df.participant_id.ne(pid);te=~tr;td=df[tr].reset_index(drop=True)
  ct,_,_,pti,_=tune(td,textX[tr]);ca,k,d,pai,am=tune(td,audioX[tr],aks,apcas)
  best=None
  for a in ALPHAS:
   p=(1-a)*pti+a*pai;m=metric(td.true_label.to_numpy(),p);key=(m['macro_f1'],m['balanced_accuracy'],m['accuracy'],-a)
   if best is None or key>best[0]:best=(key,float(a),m)
  alpha=best[1];tm=make_model(ct).fit(textX[tr],df.true_label[tr]);aa=make_model(ca,k,d).fit(audioX[tr],df.true_label[tr]);ptext=align(tm,textX[te]);pa=align(aa,audioX[te]);ptout[te]=ptext;paout[te]=pa;po[te]=(1-alpha)*ptext+alpha*pa
  fold.append({'participant_id':pid,'text_C':ct,'audio_C':ca,'k':k,'pca':d,'audio_weight':alpha,'inner_fusion_macro_f1':best[2]['macro_f1']})
 return ptout,paout,po,fold
def save_eval(out,df,sets,folds,title,notes):
 out.mkdir(parents=True,exist_ok=True);rows=[];res={}
 for name,p in sets.items():
  a=metric(df.true_label.to_numpy(),p);b=participant_metric(df,p);res[name]={'answer':a,'participant':b}
  for i,r in df.iterrows():rows.append({'method':name,'response_id':r.response_id,'participant_id':r.participant_id,'question_id':r.question_id,'true_label':r.true_label,'prediction':LABELS[p[i].argmax()],'correct':LABELS[p[i].argmax()]==r.true_label,**{f'prob_{x}':p[i,j] for j,x in enumerate(LABELS)}})
 pd.DataFrame(rows).to_csv(out/'predictions.csv',index=False,encoding='utf-8-sig');pd.DataFrame(folds).to_csv(out/'fold_selections.csv',index=False,encoding='utf-8-sig');(out/'results.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
 md=f'# {title}\n\n## 方法\n\n{notes}\n\n## 結果\n\n|手法|回答Accuracy|回答Macro-F1|被験者Accuracy|被験者Macro-F1|\n|---|---:|---:|---:|---:|\n'
 for n,z in res.items():md+=f"|{n}|{z['answer']['accuracy']:.1%} ({z['answer']['correct']}/120)|{z['answer']['macro_f1']:.3f}|{z['participant']['accuracy']:.1%} ({z['participant']['correct']}/20)|{z['participant']['macro_f1']:.3f}|\n"
 md+='\n## 注意\n\n回答Accuracyの正解は回答固有ラベルではなく被験者の点数由来ラベルであり、補助分析である。主結果は6回答の確率平均による被験者単位とする。特徴・次元・正則化・融合重みは外側評価者を除いた内側LOPOだけで選択した。現在の20名で複数候補を検証しているため、最高条件は新規参加者で固定評価する必要がある。\n'
 (out/'報告書.md').write_text(md,encoding='utf-8');return res

def load_data():
 t=pd.read_csv(ROOT/'20260810/best_model_predictions_all_120_answers.csv',encoding='utf-8-sig');t['response_id']=t.audio_file.str.replace(r'\.wav$','',regex=True);t['question_id']='q'+t.question_no.astype(str)
 return t[['response_id','participant_id','question_id','question_no','true_label','corrected_transcription','sentence_score','vocabulary_score']].sort_values(['participant_id','question_no']).reset_index(drop=True)
def step1(df):
 out=BASE/'step1_semantic_text';texts=df.corrected_transcription.fillna('').tolist();model=SentenceTransformer('intfloat/multilingual-e5-base',local_files_only=True,device='cpu')
 ae=model.encode(['query: '+x for x in texts],batch_size=16,normalize_embeddings=True,show_progress_bar=True);ref_emb=model.encode(['passage: '+REF[i] for i in range(1,7)],normalize_embeddings=True);qe=model.encode(['passage: '+QUESTION[i] for i in range(1,7)],normalize_embeddings=True)
 feats=[]
 for j,r in df.iterrows():
  q=int(r.question_no);s=r.corrected_transcription or '';hit=[bool(re.search(x,s,re.I)) for x in CONCEPT[q]];mis=[bool(re.search(x,s,re.I)) for x in MIS[q]]
  feats.append({'response_id':r.response_id,'reference_similarity':float(ae[j]@ref_emb[q-1]),'question_similarity':float(ae[j]@qe[q-1]),'concept_coverage':np.mean(hit),'concept_count':sum(hit),'misconception_count':sum(mis),'no_answer':int(bool(NOANSWER.search(s))),'log_characters':np.log1p(len(re.sub(r'\s','',s)))})
 f=pd.DataFrame(feats);f.to_csv(out/'semantic_features_120.csv',index=False,encoding='utf-8-sig') if out.mkdir(parents=True,exist_ok=True) is None else None
 b=df[['sentence_score','vocabulary_score']].to_numpy(float);s=f.drop(columns='response_id').to_numpy(float);sets={};folds=[]
 for n,x in [('従来テキスト',b),('意味特徴のみ',s),('従来＋意味特徴',np.c_[b,s])]:p,z=outer_eval(df,x,ks=tuple(range(1,min(10,x.shape[1])+1)));sets[n]=p;folds.extend([{'method':n,**v} for v in z])
 return save_eval(out,df,sets,folds,'手順1：質問別の意味的テキスト特徴','多言語E5による模範回答・質問との意味類似度、質問仕様の必須概念充足率、誤概念、無回答、回答長を作成し、従来2特徴、意味特徴、両者の結合を比較した。')
def step2(df):
 out=BASE/'step2_relative_handcrafted_audio';a=pd.read_csv(ROOT/'20260911/audio_inputs_feature_analysis/answer_features_120.csv',encoding='utf-8-sig');n=pd.read_csv(ROOT/'20260911/audio_inputs_feature_analysis/normal_features_20.csv',encoding='utf-8-sig')
 a['response_id']=a.audio_file.str.replace(r'\.wav$','',regex=True).str.replace('normal/','',regex=False);candidates=['duration_seconds','speech_ratio','silence_ratio','speech_segment_count','leading_silence_seconds','trailing_silence_seconds','pause_over_0_25_count','pause_over_0_5_count','pause_over_1_0_count','pause_over_0_5_per_minute','speech_segment_seconds_mean','speech_segment_seconds_std','speech_segment_seconds_max','rms_mean','rms_std','zero_crossing_rate_mean','spectral_centroid_hz_mean','spectral_centroid_hz_std','spectral_bandwidth_hz_mean','spectral_flatness_mean','f0_hz_mean','f0_hz_std','f0_range_hz','voiced_frame_ratio','onset_per_minute','spectral_entropy_mean','spectral_flux_mean','spectral_flux_std','jitter_frame_period_proxy']
 candidates=[x for x in candidates if x in a and x in n];merged=df[['response_id','participant_id']].merge(a[['response_id',*candidates]],on='response_id',validate='one_to_one').merge(n[['participant_id',*candidates]],on='participant_id',suffixes=('_answer','_normal'),validate='many_to_one');x=[]
 for c in candidates:
  aa=merged[c+'_answer'].to_numpy(float);nn=merged[c+'_normal'].to_numpy(float);x.append(2*(aa-nn)/(np.abs(aa)+np.abs(nn)+1e-6))
 X=np.stack(x,1);pd.DataFrame(X,columns=['relative_'+c for c in candidates]).assign(response_id=merged.response_id).to_csv(out/'relative_handcrafted_features_120.csv',index=False,encoding='utf-8-sig') if out.mkdir(parents=True,exist_ok=True) is None else None
 b=df[['sentence_score','vocabulary_score']].to_numpy(float);pt,pa,pf,z=outer_audio_fusion(df,b,X,aks=tuple(range(1,11)));res=save_eval(out,df,{'従来テキスト':pt,'相対音声特徴のみ':pa,'テキスト＋相対音声':pf},z,'手順2：基準音声に対する手設計特徴の相対差','回答音声と基準音声の29候補特徴から、有界な対称相対差を作成した。内側LOPOで1～10特徴と正則化、融合重みを選択した。')
 return res
def step3(df):
 out=BASE/'step3_ssl_embedding_difference';man=json.loads((ROOT/'20260810/audio_embedding_rag/embedding_manifest.json').read_text());nman=json.loads((ROOT/'20260811/normal_embedding_manifest.json').read_text());order=[Path(r['audio_file']).stem for r in man['records']];assert order==df.response_id.tolist();nids=[r['participant_id'] for r in nman['records']];idx={p:i for i,p in enumerate(nids)};b=df[['sentence_score','vocabulary_score']].to_numpy(float);sets={};folds=[];features={}
 for short,label in [('wavlm_base_plus','WavLM'),('hubert_base_ls960','HuBERT')]:
  av=np.load(ROOT/f'20260810/audio_embedding_rag/{short}_embeddings.npz')['layer_12'];nv=np.load(ROOT/f'20260811/normal_{short}_embeddings.npz')['layer_12'];raw=normalize(av);diff=av-np.stack([nv[idx[p]] for p in df.participant_id]);features[label+'回答']=raw;features[label+'差分']=diff
 features['WavLM＋HuBERT差分']=np.c_[features['WavLM差分'],features['HuBERT差分']]
 np.savez_compressed(out/'embedding_features.npz',**{re.sub(r'[^A-Za-z0-9]+','_',k):v for k,v in features.items()}) if out.mkdir(parents=True,exist_ok=True) is None else None
 # With only 19 training participants, larger searches are unstable and costly.
 pcas=(2,5,10)
 for name,x in features.items():
  pt,pa,pf,z=outer_audio_fusion(df,b,x,apcas=pcas);sets[name+'のみ']=pa;sets['テキスト＋'+name]=pf;folds.extend([{'feature_set':name,**v} for v in z])
 # Add one text baseline (identical across runs).
 p,_=outer_eval(df,b);sets={'従来テキスト':p,**sets}
 return save_eval(out,df,sets,folds,'手順3：WavLM・HuBERT埋め込みの基準音声差分','既存のWavLM/HuBERT最終層平均埋め込みを使用し、回答埋め込み、同一話者の基準音声を引いた差分、両モデル差分の結合を比較した。音声モデル本体は固定し、PCA 2～20次元、ロジスティック回帰、融合重みを内側LOPOで選択した。')
def main():
 warnings.filterwarnings('ignore',message='Features .* are constant')
 warnings.filterwarnings('ignore',category=RuntimeWarning)
 BASE.mkdir(parents=True,exist_ok=True);df=load_data();assert len(df)==120 and df.participant_id.nunique()==20
 if not (BASE/'step1_semantic_text/results.json').exists():print('STEP 1',flush=True);step1(df)
 else:print('STEP 1 already complete',flush=True)
 if not (BASE/'step2_relative_handcrafted_audio/results.json').exists():print('STEP 2',flush=True);step2(df)
 else:print('STEP 2 already complete',flush=True)
 print('STEP 3',flush=True);step3(df);print('DONE',flush=True)
if __name__=='__main__':main()
