#!/usr/bin/env python3
"""Middle-class structure, measurement reliability, and 80% candidate sensitivity."""
from __future__ import annotations
from itertools import product
from pathlib import Path
import json,re
import numpy as np,pandas as pd,librosa
from scipy.signal import butter,sosfilt
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent/'interim_robustness_analyses'; OUT.mkdir(parents=True,exist_ok=True)
LABELS=np.array(['低','中','高']); TEXT=['sentence_score','vocabulary_score']
AUDIO=['response_onset_latency_seconds','internal_pause_over_0_5_per_minute','internal_speech_ratio','continuous_speech_mean_seconds']
FIXED=['response_onset_latency_seconds','internal_speech_ratio','continuous_speech_mean_seconds']
SR=16000;FRAME=512;HOP=160

def spans(mask):
 d=np.diff(np.r_[False,mask,False].astype(np.int8));return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))
def clean(mask,min_speech,fill_gap):
 x=mask.copy();ms=round(min_speech*SR/HOP);fg=round(fill_gap*SR/HOP)
 for s,e in spans(x):
  if e-s<ms:x[s:e]=False
 for s,e in spans(~x):
  if s>0 and e<len(x) and e-s<fg:x[s:e]=True
 return x
def extract(path,setting):
 y,_=librosa.load(path,sr=SR,mono=True)
 if setting.get('peak_normalize') and np.max(np.abs(y))>0:y=y/np.max(np.abs(y))*.95
 if setting.get('highpass'):
  y=sosfilt(butter(4,80,btype='highpass',fs=SR,output='sos'),y)
 rms=librosa.feature.rms(y=y,frame_length=FRAME,hop_length=HOP,center=True)[0];db=20*np.log10(rms+1e-10)
 noise,speech=np.percentile(db,[10,90]);thr=max(noise+setting['alpha']*(speech-noise),db.max()-setting['peak_cap'])
 active=clean(db>thr,setting['min_speech'],setting['fill_gap']);ss=spans(active)
 if not ss:return {x:np.nan for x in AUDIO}
 first,last=ss[0][0],ss[-1][1];pa=np.array([(e-s)*HOP/SR for s,e in spans(~active) if s>=first and e<=last and s>first and e<last]);ut=np.array([(e-s)*HOP/SR for s,e in ss]);span=max((last-first)*HOP/SR,1e-9)
 return {'response_onset_latency_seconds':first*HOP/SR,'internal_pause_over_0_5_per_minute':np.sum(pa>setting['pause_cut'])/(span/60),'internal_speech_ratio':max(0,1-pa.sum()/span),'continuous_speech_mean_seconds':ut.mean()}
def load():
 t=pd.read_csv(ROOT/'20260810/best_model_predictions_all_120_answers.csv',encoding='utf-8-sig');t['response_id']=t.audio_file.str.replace(r'\.wav$','',regex=True);t['question_id']='q'+t.question_no.astype(str)
 a=pd.read_csv(ROOT/'20260911/participant_level_revalidation/refined_fluency_features_120.csv',encoding='utf-8-sig');n=pd.read_csv(ROOT/'20260914/speaker_question_calibrated_gate/normal_refined_features_20.csv',encoding='utf-8-sig')
 d=t[['response_id','participant_id','question_id','true_label',*TEXT]].merge(a[['response_id',*AUDIO]],on='response_id').merge(n[['participant_id',*[f'normal_{x}' for x in AUDIO]]],on='participant_id');return d.sort_values(['participant_id','question_id']).reset_index(drop=True)
def clf(c):return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=3000,random_state=42))
def align(m,x):
 r=m.predict_proba(x);p=np.zeros((len(x),3))
 for j,z in enumerate(m.classes_):p[:,np.where(LABELS==z)[0][0]]=r[:,j]
 return p
def xform(tr,te,features,floor_mult,qmode):
 a=tr[features].to_numpy(float);n=tr[[f'normal_{x}' for x in features]].to_numpy(float);b=te[features].to_numpy(float);m=te[[f'normal_{x}' for x in features]].to_numpy(float)
 floor=np.maximum(np.nanmedian(np.abs(n),axis=0)*floor_mult,1e-3);x=(a-n)/(np.abs(n)+floor);z=(b-m)/(np.abs(m)+floor)
 if qmode!='none':
  for q in sorted(tr.question_id.unique()):
   ix=tr.question_id.eq(q).to_numpy();jx=te.question_id.eq(q).to_numpy();med=np.nanmedian(x[ix],0)
   if qmode=='center':scale=np.ones(len(features))
   else:scale=np.nanpercentile(x[ix],75,0)-np.nanpercentile(x[ix],25,0);scale[scale<1e-6]=1
   x[ix]=(x[ix]-med)/scale;z[jx]=(z[jx]-med)/scale
 return np.c_[tr[TEXT],x],np.c_[te[TEXT],z]
def aggregate(p,how):
 if how=='mean':z=p.mean(0)
 elif how=='median':z=np.median(p,0)
 elif how=='trimmed':z=np.sort(p,axis=0)[1:-1].mean(0)
 else:
  w=np.maximum(np.sort(p,axis=1)[:,-1]-np.sort(p,axis=1)[:,-2],.05);z=np.average(p,axis=0,weights=w)
 return z/z.sum()
def fixed_oof(d,features=FIXED,c=.1,floor=.1,qmode='center'):
 p=np.zeros((len(d),3))
 for pid in d.participant_id.unique():
  it=d.participant_id.ne(pid);iv=~it;x,z=xform(d[it],d[iv],features,floor,qmode);p[iv]=align(clf(c).fit(x,d.loc[it,'true_label']),z)
 return p
def pmetrics(d,p,agg):
 y=[];pp=[];ids=[]
 for pid,g in d.groupby('participant_id',sort=True):ids.append(pid);y.append(g.true_label.iloc[0]);pp.append(aggregate(p[g.index],agg))
 y=np.array(y);pp=np.stack(pp);pr=LABELS[pp.argmax(1)];cm=confusion_matrix(y,pr,labels=LABELS)
 return {'accuracy':accuracy_score(y,pr),'macro_f1':f1_score(y,pr,labels=LABELS,average='macro',zero_division=0),'middle_recall':cm[1,1]/max(cm[1].sum(),1),'confusion_matrix':cm.tolist()},pd.DataFrame({'participant_id':ids,'true_label':y,'predicted_label':pr,'correct':y==pr})
def middle_analysis(d,p):
 sem=pd.read_csv(ROOT/'20260915/steps1_to3_results/step1_semantic_text/semantic_features_120.csv',encoding='utf-8-sig').set_index('response_id')
 rows=[]
 for pid,g in d.groupby('participant_id',sort=True):
  q=p[g.index];pred=q.argmax(1);m=q.mean(0);sd=q.std(0);counts=np.bincount(pred,minlength=3);major=counts.max()/6
  rows.append({'participant_id':pid,'true_label':g.true_label.iloc[0],'mean_prob_low':m[0],'mean_prob_mid':m[1],'mean_prob_high':m[2],'probability_sd_mean':sd.mean(),'ordinal_prediction_sd':np.std(pred),'low_prediction_ratio':counts[0]/6,'middle_prediction_ratio':counts[1]/6,'high_prediction_ratio':counts[2]/6,'low_high_both_present':int(counts[0]>0 and counts[2]>0),'prediction_agreement_ratio':major,'probability_entropy_mean':float(np.mean(-np.sum(q*np.log(np.clip(q,1e-12,1)),axis=1)/np.log(3))),'no_answer_count':int(sem.loc[g.response_id,'no_answer'].sum())})
 x=pd.DataFrame(rows);x.to_csv(OUT/'middle_structure_by_participant.csv',index=False,encoding='utf-8-sig')
 num=[c for c in x.columns if c not in ('participant_id','true_label')];summ=x.groupby('true_label')[num].agg(['mean','median','std']);summ.columns=[f'{a}_{b}' for a,b in summ.columns];summ.reset_index().to_csv(OUT/'middle_structure_by_class.csv',index=False,encoding='utf-8-sig')
 mid=x[x.true_label.eq('中')];other=x[~x.true_label.eq('中')]
 evidence={'middle_n':len(mid),'middle_low_high_mix_rate':float(mid.low_high_both_present.mean()),'other_low_high_mix_rate':float(other.low_high_both_present.mean()),'middle_mean_prediction_agreement':float(mid.prediction_agreement_ratio.mean()),'other_mean_prediction_agreement':float(other.prediction_agreement_ratio.mean()),'middle_mean_probability_sd':float(mid.probability_sd_mean.mean()),'other_mean_probability_sd':float(other.probability_sd_mean.mean()),'middle_mean_no_answer_count':float(mid.no_answer_count.mean()),'other_mean_no_answer_count':float(other.no_answer_count.mean())}
 (OUT/'middle_structure_summary.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2));return evidence
def reliability(d):
 base={'alpha':.35,'peak_cap':30,'min_speech':.10,'fill_gap':.15,'pause_cut':.5,'peak_normalize':False,'highpass':False}
 settings={'baseline':base,'threshold_low':{**base,'alpha':.25},'threshold_high':{**base,'alpha':.45},'peak_cap_25db':{**base,'peak_cap':25},'peak_cap_35db':{**base,'peak_cap':35},'min_speech_005':{**base,'min_speech':.05},'min_speech_020':{**base,'min_speech':.20},'fill_gap_010':{**base,'fill_gap':.10},'fill_gap_025':{**base,'fill_gap':.25},'pause_cut_035':{**base,'pause_cut':.35},'pause_cut_075':{**base,'pause_cut':.75},'peak_normalize':{**base,'peak_normalize':True},'highpass_80hz':{**base,'highpass':True}}
 files=sorted((ROOT/'audio_inputs').glob('*_q[1-6].wav'))+sorted((ROOT/'audio_inputs/normal').glob('*.wav'));rows=[]
 for si,(name,s) in enumerate(settings.items(),1):
  for path in files:
   if path.parent.name=='normal':pid=re.sub(r'_(normal|noraml)$','',path.stem);rid='normal_'+pid;kind='normal'
   else:pid=path.stem.rsplit('_q',1)[0];rid=path.stem;kind='answer'
   rows.append({'setting':name,'recording_id':rid,'participant_id':pid,'kind':kind,**extract(path,s)})
  print(f'[reliability {si}/{len(settings)}] {name}',flush=True)
 allx=pd.DataFrame(rows);allx.to_csv(OUT/'vad_sensitivity_features_1820.csv',index=False,encoding='utf-8-sig');b=allx[allx.setting.eq('baseline')].set_index('recording_id');res=[]
 for name,g in allx.groupby('setting'):
  z=g.set_index('recording_id').loc[b.index]
  for f in AUDIO:
   rho=spearmanr(b[f],z[f],nan_policy='omit').statistic;den=np.maximum(np.abs(b[f].to_numpy(float)),1e-6);rel=np.nanmedian(np.abs(z[f]-b[f])/den)
   res.append({'setting':name,'feature':f,'spearman_rho_vs_baseline':rho,'median_absolute_relative_change':rel,'median_absolute_change':np.nanmedian(np.abs(z[f]-b[f]))})
 rr=pd.DataFrame(res);rr.to_csv(OUT/'measurement_reliability.csv',index=False,encoding='utf-8-sig');return rr,allx
def reliability_predictions(d,allx):
 rows=[];pred_tables={}
 for name,g in allx.groupby('setting',sort=True):
  aa=g[g.kind.eq('answer')][['recording_id',*AUDIO]].rename(columns={'recording_id':'response_id'})
  nn=g[g.kind.eq('normal')][['participant_id',*AUDIO]].rename(columns={x:f'normal_{x}' for x in AUDIO})
  z=d[['response_id','participant_id','question_id','true_label',*TEXT]].merge(aa,on='response_id',validate='one_to_one').merge(nn,on='participant_id',validate='many_to_one').sort_values(['participant_id','question_id']).reset_index(drop=True)
  p=fixed_oof(z);m,pr=pmetrics(z,p,'confidence_weighted');pred_tables[name]=pr.set_index('participant_id')
  rows.append({'setting':name,'accuracy':m['accuracy'],'macro_f1':m['macro_f1'],'middle_recall':m['middle_recall'],'confusion_matrix':json.dumps(m['confusion_matrix'])})
 base=pred_tables['baseline'];out=[]
 for r in rows:
  z=pred_tables[r['setting']];r['participants_prediction_changed_vs_baseline']=int((z.predicted_label!=base.predicted_label).sum());r['improved_vs_baseline']=int((~base.correct&z.correct).sum());r['worsened_vs_baseline']=int((base.correct&~z.correct).sum());out.append(r)
 q=pd.DataFrame(out);q.to_csv(OUT/'vad_setting_prediction_robustness.csv',index=False,encoding='utf-8-sig');return q
def sensitivity(d):
 subsets=[FIXED,[FIXED[1],FIXED[2]],[FIXED[0],FIXED[2]],[FIXED[0],FIXED[1]]];rows=[];preds=[]
 for features,c,floor,qmode,agg in product(subsets,[.03,.1,.3],[.05,.1,.2],['none','center','robust'],['mean','median','trimmed','confidence_weighted']):
  p=fixed_oof(d,features,c,floor,qmode);m,pr=pmetrics(d,p,agg);name=f"{'|'.join(features)}__C{c}__floor{floor}__{qmode}__{agg}"
  rows.append({'condition':name,'features':';'.join(features),'feature_count':len(features),'C':c,'floor_multiplier':floor,'question_correction':qmode,'aggregator':agg,**{k:v for k,v in m.items() if k!='confusion_matrix'},'confusion_matrix':json.dumps(m['confusion_matrix'])})
  pr.insert(0,'condition',name);preds.append(pr)
 z=pd.DataFrame(rows).sort_values(['macro_f1','accuracy'],ascending=False);z.to_csv(OUT/'candidate_sensitivity_432_conditions.csv',index=False,encoding='utf-8-sig');pd.concat(preds).to_csv(OUT/'candidate_sensitivity_predictions.csv',index=False,encoding='utf-8-sig')
 return z
def reports(d,mid,rr,predrob,sens):
 near=sens[(sens.accuracy>=.7)];best=sens.iloc[0];base=sens.query("feature_count==3 and C==0.1 and floor_multiplier==0.1 and question_correction=='center' and aggregator=='confidence_weighted'").iloc[0]
 unstable=rr[rr.setting.ne('baseline')].groupby('feature').agg(min_rho=('spearman_rho_vs_baseline','min'),max_median_relative_change=('median_absolute_relative_change','max')).reset_index()
 md=f'''# 中理解度の構造分析

固定80%候補の回答確率を用いて6回答内のばらつきを調べた。中理解度6名のうち低予測と高予測の両方を含む割合は{mid['middle_low_high_mix_rate']:.1%}、低・高理解度14名では{mid['other_low_high_mix_rate']:.1%}だった。6回答の多数派一致率は中{mid['middle_mean_prediction_agreement']:.1%}、その他{mid['other_mean_prediction_agreement']:.1%}、回答確率の標準偏差平均は中{mid['middle_mean_probability_sd']:.3f}、その他{mid['other_mean_probability_sd']:.3f}だった。明示的無回答数の平均は中{mid['middle_mean_no_answer_count']:.2f}件、その他{mid['other_mean_no_answer_count']:.2f}件だった。

これらは「中が低と高の混在として明瞭に区別できるか」を示す記述統計であり、人数が6名のため確定的な特徴とは扱わない。
''';(OUT/'手順5_中理解度構造分析.md').write_text(md,encoding='utf-8')
 tab='\n'.join(f"|{r.feature}|{r.min_rho:.3f}|{r.max_median_relative_change:.1%}|" for r in unstable.itertuples())
 nonbase=predrob[predrob.setting.ne('baseline')]
 md=f'''# 音声特徴の測定信頼性

同じ回答・基準音声140件を13種類のVAD・信号処理設定で再抽出し、標準設定との順位相関と変動量を比較した。

|特徴|最小Spearman相関|最大中央値相対変動|
|---|---:|---:|
{tab}

相関が低い、または相対変動が大きい特徴は、VAD設定依存性が高い。VAD・信号処理設定を変えた場合、被験者予測が標準設定から変化した人数は最小{int(nonbase.participants_prediction_changed_vs_baseline.min())}名、最大{int(nonbase.participants_prediction_changed_vs_baseline.max())}名、Accuracyは{nonbase.accuracy.min():.1%}～{nonbase.accuracy.max():.1%}だった。詳細は `measurement_reliability.csv` と `vad_setting_prediction_robustness.csv` に保存した。
''';(OUT/'手順6_特徴測定信頼性.md').write_text(md,encoding='utf-8')
 md=f'''# 探索上80%候補の感度分析

固定候補の周辺432条件を比較した。元の80%条件はAccuracy {base.accuracy:.1%}、Macro-F1 {base.macro_f1:.3f}で再現した。最高はAccuracy {best.accuracy:.1%}、Macro-F1 {best.macro_f1:.3f}だったが、すべて同じ20名を見た探索値である。70%以上を保った条件は{len(near)}/432件、80%以上は{int((sens.accuracy>=.8).sum())}/432件だった。

最高条件: 特徴 `{best.features}`、C={best.C}、安定化係数={best.floor_multiplier}、質問補正={best.question_correction}、集約={best.aggregator}。

高精度が周辺の多数条件でも再現すれば一点だけの偶然ではない可能性が増すが、最終的な有効性は新規参加者で確認する必要がある。
''';(OUT/'手順7_80パーセント候補感度分析.md').write_text(md,encoding='utf-8')
 overall=f'''# 中理解度・測定信頼性・候補感度の総合報告

## 実施内容

1. 固定候補の120回答確率から、中理解度の6回答内構造を集計した。
2. 140音声を13設定で再抽出し、4音声特徴の測定信頼性を確認した。
3. 80%候補の周辺432条件をLOPOで比較した。

## 主な結果

- 中理解度の低・高予測混在率は{mid['middle_low_high_mix_rate']:.1%}、その他は{mid['other_low_high_mix_rate']:.1%}だった。
- 元の固定候補80%は再現し、70%以上の周辺条件は{len(near)}/432件、80%以上は{int((sens.accuracy>=.8).sum())}/432件だった。
- これらは現在の20名を用いた探索的分析であり、新規参加者用の固定仕様は変更していない。
''';(OUT/'総合報告書.md').write_text(overall,encoding='utf-8')
def main():
 d=load();p=fixed_oof(d);m,pr=pmetrics(d,p,'confidence_weighted');assert abs(m['accuracy']-.8)<1e-9
 pd.DataFrame({'response_id':d.response_id,'participant_id':d.participant_id,'question_id':d.question_id,'true_label':d.true_label,**{f'prob_{z}':p[:,i] for i,z in enumerate(LABELS)}}).to_csv(OUT/'fixed80_answer_probabilities.csv',index=False,encoding='utf-8-sig')
 mid=middle_analysis(d,p);rr,allx=reliability(d);predrob=reliability_predictions(d,allx);sens=sensitivity(d);reports(d,mid,rr,predrob,sens);print(json.dumps({'middle':mid,'sensitivity_best':sens.iloc[0].to_dict()},ensure_ascii=False,default=str,indent=2))
if __name__=='__main__':main()
