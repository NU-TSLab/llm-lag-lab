"""Rank 21 features under frozen winning VAD, reusing invariant acoustic cache."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/'20261029/six_step_diagnostics'))
import analyze as a
N={'response_onset_latency_seconds':'発声待ち時間','continuous_speech_mean_seconds':'連続発話時間（平均）','internal_speech_ratio':'内部発話割合','duration':'録音時間','span':'回答区間長','active_total':'総活動時間','pause_mean':'内部ポーズ平均時間','pause_max':'内部ポーズ最大時間','pause_rate':'0.5秒超ポーズ頻度','run_sd':'連続発話時間の標準偏差','run_max':'最大連続発話時間','run_rate':'活動区間数／分','rms_mean':'平均音量（RMS）','rms_sd':'音量の標準偏差（RMS）','active_db_sd':'活動中音量の標準偏差（dB）','centroid_mean':'スペクトル重心の平均','centroid_sd':'スペクトル重心の標準偏差','bandwidth_mean':'スペクトル帯域幅の平均','flatness_mean':'スペクトル平坦度の平均','flux_mean':'スペクトル変化量の平均','zcr_mean':'ゼロ交差率の平均'}
def main():
 a.r.init();G=a.r.G;c=a.WIN
 qc=pd.read_csv(a.r.OUT/'source_hashes_private.csv');cached=pd.read_csv(ROOT/'20261022/expanded_audio_correlations/recording_features_196.csv').set_index('audio_file')
 meta=json.loads((ROOT/'20261022/expanded_audio_correlations/metadata.json').read_text());rec=[]
 for i,rr in enumerate(qc.itertuples()):
  assert meta['audio_sha256'][rr.path]==rr.sha256
  v=cached.loc[rr.path].to_dict();db=G['db'][i]
  thr=max(G['qlo'][i]+c['alpha']*(G['qhi'][i]-G['qlo'][i]),G['peaks'][i]-c['cap_db'])+c['shift_db'];mask=db>thr
  for s,e in a.m.spans(mask):
   if e-s<round(c['min_speech_seconds']/.01):mask[s:e]=False
  for s,e in a.m.spans(~mask):
   if s>0 and e<len(mask) and e-s<round(c['gap_seconds']/.01):mask[s:e]=True
  runs=a.m.spans(mask);assert runs
  first,last=runs[0][0],runs[-1][1];span=(last-first)*.01
  pauses=np.array([(e-s)*.01 for s,e in a.m.spans(~mask) if s>first and e<last]);lengths=np.array([(e-s)*.01 for s,e in runs])
  v.update(response_onset_latency_seconds=first*.01,continuous_speech_mean_seconds=lengths.mean(),internal_speech_ratio=1-pauses.sum()/span,span=span,active_total=lengths.sum(),pause_mean=pauses.mean() if len(pauses) else 0.,pause_max=pauses.max() if len(pauses) else 0.,pause_rate=(pauses>.5).sum()*60/span,run_sd=lengths.std(),run_max=lengths.max(),run_rate=len(lengths)*60/span,active_db_sd=db[mask].std())
  rec.append(v)
 rec=pd.DataFrame(rec)[list(N)];x=rec.iloc[G['aidx']].to_numpy();n=rec.iloc[G['nidx']].to_numpy();floors=np.maximum(np.median(abs(n),axis=0)*.1,.001)
 ans=G['d'][['participant_id','question_id','cohort']].copy()
 for j,f in enumerate(N):ans[f]=x[:,j];ans['relative_'+f]=(x[:,j]-n[:,j])/(abs(n[:,j])+floors[j])
 part=ans.groupby(['participant_id','cohort']).mean(numeric_only=True).reset_index()
 ref=pd.read_csv(OUT/'被験者別特徴量_28名.csv').set_index('participant_id');part['score']=part.participant_id.map(ref.score)
 for f in a.r.F:
  for prefix in ['', 'relative_']:assert np.allclose(part[prefix+f],ref.loc[part.participant_id,prefix+f])
 part.to_csv(OUT/'21特徴_被験者平均.csv',index=False,encoding='utf-8-sig')
 rng=np.random.default_rng(20261029);rows=[];B=99999
 for cohort in ['old20','new8']:
  g=part[part.cohort==cohort];cols=[*N,*['relative_'+f for f in N]];X=rankdata(g[cols].to_numpy(),axis=0);X-=X.mean(0);den=np.linalg.norm(X,axis=0);assert (den>0).all();X/=den
  y=rankdata(g.score);y-=y.mean();y/=np.linalg.norm(y);rho=y@X;exceed=np.zeros(len(cols),int)
  for start in range(0,B,1000):
   order=np.argsort(rng.random((min(1000,B-start),len(g))),axis=1);exceed+=(abs(y[order]@X)>=abs(rho)-1e-12).sum(0)
  for j,col in enumerate(cols):
   f=col.removeprefix('relative_');rows.append(dict(cohort=cohort,n=len(g),representation='補正後' if col.startswith('relative_') else '補正前',feature=f,name=N[f],rho=rho[j],abs_rho=abs(rho[j]),permutation_p=(exceed[j]+1)/(B+1)))
 result=pd.DataFrame(rows);p=result.permutation_p.to_numpy();order=np.argsort(p);q=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1].clip(0,1);result.loc[order,'bh_q84']=q
 result=result.sort_values(['cohort','representation','abs_rho','feature'],ascending=[True,True,False,True]);result['rank']=result.groupby(['cohort','representation']).cumcount()+1
 result.to_csv(OUT/'21特徴_全相関.csv',index=False,encoding='utf-8-sig');top=result[result['rank']<=10];top.to_csv(OUT/'21特徴_相関上位10.csv',index=False,encoding='utf-8-sig')
 text=['# 相関の強い音声特徴：旧20名・新8名の上位10件','',
 '82.1%設定の21候補を比較。Spearman相関の絶対値順で、負号は得点が高いほど小さい方向。補正前・後を分け、各人6回答を平均した。補正の定数は直前の比較とそろえた全28名基準（記述統計用）。LOPOの学習側だけで求めた入力そのものではない。',
 '時間・ポーズ・活動中音量は保存されたRMS音量系列から再計算。録音全体のRMS・スペクトル・ゼロ交差率はVADに依存しないため、原音ハッシュが一致する既存抽出値を再利用した。3主要特徴の補正前後が直前の比較と一致することを検証済み。F0・声質・フィラー・話速等はこの21候補には含めていない。','']
 for rep in ['補正前','補正後']:
  text+=['## '+rep,'','|順位|旧20名の特徴|ρ|新8名の特徴|ρ|','|---|---|---:|---|---:|']
  old=top[(top.cohort=='old20')&(top.representation==rep)].sort_values('rank');new=top[(top.cohort=='new8')&(top.representation==rep)].sort_values('rank')
  for (i,u),(_,v) in zip(old.iterrows(),new.iterrows()):text.append(f'|{u["rank"]}|{u["name"]}|{u.rho:+.3f}|{v["name"]}|{v.rho:+.3f}|')
 text+=['','## 解釈上の注意','',
 '両側置換検定99,999回、21特徴×2表現×2群＝84検定をBH補正。p・qはCSVに保存。最高設定は同じ28名から選んでいるため、この補正だけで過去の設定探索の選択バイアスは除けない。群間の相関差の有意性を検定したものではない。',
 '上位10件は採用が決まった10特徴ではない。同じ発声区間から作る時間・ポーズ特徴は重複しやすい。音量・スペクトルには録音条件や声質も反映される。新8名は高クラスがなく得点範囲も狭いため、旧20名との順位差だけでデータ不良や知識との因果関係を結論しない。',
 '発声待ち時間の起点は録音開始。総活動時間には結合した短い無音が含まれる。ポーズなしの平均・最大は0。スペクトル・RMS・ゼロ交差率は非発声を含む全フレーム。活動中音量のみVAD活動フレーム。',
 '', '`./rakuten-env/bin/python 20261029/cohort_feature_comparison/rank21.py`']
 (OUT/'21特徴_相関上位10比較.md').write_text('\n'.join(text)+'\n',encoding='utf-8');print('\n'.join(text))
if __name__=='__main__':main()
