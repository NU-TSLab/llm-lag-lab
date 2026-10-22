from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import librosa
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261019/comprehension_models'))
from model_utils import AUDIO,spans,sha256
N={AUDIO[0]:'回答開始潜時',AUDIO[1]:'内部発話割合',AUDIO[2]:'連続発話時間（平均）',
 'duration':'録音時間','span':'回答区間長','active_total':'総発話時間','pause_mean':'内部ポーズ平均時間','pause_max':'内部ポーズ最大時間','pause_rate':'0.5秒超ポーズ頻度',
 'run_sd':'連続発話時間の標準偏差','run_max':'最大連続発話時間','run_rate':'発話区間数／分',
 'rms_mean':'平均音量（RMS）','rms_sd':'音量の標準偏差（RMS）','active_db_sd':'発話中音量の標準偏差（dB）',
 'centroid_mean':'スペクトル重心の平均','centroid_sd':'スペクトル重心の標準偏差','bandwidth_mean':'スペクトル帯域幅の平均',
 'flatness_mean':'スペクトル平坦度の平均','flux_mean':'スペクトル変化量の平均','zcr_mean':'ゼロ交差率の平均'}
def extract(path):
 y,sr=librosa.load(path,sr=16000,mono=True);rms=librosa.feature.rms(y=y,frame_length=512,hop_length=160)[0]
 db=20*np.log10(rms+1e-10);thr=max(np.percentile(db,10)+.35*(np.percentile(db,90)-np.percentile(db,10)),db.max()-30)
 active=db>thr
 for s,e in spans(active):
  if e-s<10:active[s:e]=False
 for s,e in spans(~active):
  if s>0 and e<len(active) and e-s<15:active[s:e]=True
 runs=spans(active);assert runs
 first,last=runs[0][0],runs[-1][1];span=(last-first)*.01
 pauses=np.array([(e-s)*.01 for s,e in spans(~active) if s>first and e<last]);lengths=np.array([(e-s)*.01 for s,e in runs])
 S=np.abs(librosa.stft(y,n_fft=512,hop_length=160));cent=librosa.feature.spectral_centroid(S=S,sr=sr)[0]
 band=librosa.feature.spectral_bandwidth(S=S,sr=sr)[0];flat=librosa.feature.spectral_flatness(S=S)[0]
 normalized=S/(np.linalg.norm(S,axis=0,keepdims=True)+1e-12);flux=np.linalg.norm(np.diff(normalized,axis=1),axis=0)
 return {AUDIO[0]:first*.01,AUDIO[1]:1-pauses.sum()/span,AUDIO[2]:float(lengths.mean()),'duration':len(y)/sr,'span':span,'active_total':float(lengths.sum()),
 'pause_mean':float(pauses.mean()) if len(pauses) else 0.,'pause_max':float(pauses.max()) if len(pauses) else 0.,'pause_rate':float((pauses>.5).sum()*60/span),
 'run_sd':float(lengths.std()),'run_max':float(lengths.max()),'run_rate':len(lengths)*60/span,'rms_mean':float(rms.mean()),'rms_sd':float(rms.std()),
 'active_db_sd':float(db[active].std()),'centroid_mean':float(cent.mean()),'centroid_sd':float(cent.std()),'bandwidth_mean':float(band.mean()),'flatness_mean':float(flat.mean()),'flux_mean':float(flux.mean()),'zcr_mean':float(librosa.feature.zero_crossing_rate(y,frame_length=512,hop_length=160).mean())}
old=pd.read_csv(ROOT/'20261019/comprehension_models/artifacts/existing_data_manifest.csv');old['cohort']='旧20名'
new=pd.read_csv(ROOT/'20261022/audio_inference_8/input_manifest.csv');new['cohort']='新8名'
m=pd.concat([old,new],ignore_index=True);assert len(m)==168 and m.participant_id.nunique()==28
paths=list(dict.fromkeys(list(m.answer_audio)+list(m.normal_audio)));hashes={p:sha256(p) for p in paths};cache={}
for i,p in enumerate(paths):
 cache[p]=extract(p)
 if (i+1)%10==0 or i+1==len(paths):print(f'[音声再抽出] {i+1}/{len(paths)}',flush=True)
pd.DataFrame([dict(audio_file=p,**v) for p,v in cache.items()]).to_csv(OUT/'recording_features_196.csv',index=False,encoding='utf-8-sig')
# 元3特徴が以前の抽出と一致することを確認。
refs=pd.concat([pd.read_csv(ROOT/'20261019/comprehension_models/artifacts/training_features_120.csv'),pd.read_csv(ROOT/'20261022/audio_inference_8/predictions/extracted_features.csv')],ignore_index=True).set_index(['participant_id','question_id'])
for _,r in m.iterrows():
 assert np.allclose([cache[r.answer_audio][f] for f in AUDIO],refs.loc[(r.participant_id,r.question_id),AUDIO].to_numpy(float),atol=1e-10)
normal_old=np.array([[cache[p][f] for f in N] for p in old.normal_audio])
floors=np.maximum(np.median(np.abs(normal_old),axis=0)*.1,.001)
rows=[]
for _,r in m.iterrows():
 a=cache[r.answer_audio];n=cache[r.normal_audio]
 rows.append(dict(participant_id=r.participant_id,cohort=r.cohort,question_id=r.question_id,**a,**{'relative_'+f:(a[f]-n[f])/(abs(n[f])+floors[j]) for j,f in enumerate(N)}))
answers=pd.DataFrame(rows);answers.to_csv(OUT/'answer_features_168.csv',index=False,encoding='utf-8-sig')
scores=pd.concat([pd.read_csv(ROOT/'score.csv',encoding='cp932'),pd.read_csv(ROOT/'20261019/comprehension_models/input_audio/score.csv')],ignore_index=True).rename(columns={'参加者ID':'participant_id','テスト点数':'test_score'})
d=answers.groupby(['participant_id','cohort'])[[*N,*['relative_'+f for f in N]]].mean().reset_index().merge(scores[['participant_id','test_score']],on='participant_id',validate='one_to_one')
assert len(d)==28;d.to_csv(OUT/'participant_features_28.csv',index=False,encoding='utf-8-sig')
rng=np.random.default_rng(20261022);results=[];B=99999
for cohort,g in [('旧20名',d[d.cohort=='旧20名']),('新8名',d[d.cohort=='新8名']),('合計28名',d)]:
 cols=[*N,*['relative_'+f for f in N]];X=rankdata(g[cols].to_numpy(),axis=0);X-=X.mean(axis=0)
 X/=np.sqrt((X*X).sum(axis=0));y=rankdata(g.test_score);y-=y.mean();y/=np.linalg.norm(y);rho=y@X
 exceed=np.zeros(len(cols),dtype=int)
 for start in range(0,B,1000):
  perm=np.argsort(rng.random((min(1000,B-start),len(g))),axis=1)
  exceed+=(np.abs(y[perm]@X)>=np.abs(rho)-1e-12).sum(axis=0)
 for j,col in enumerate(cols):
  base=col.removeprefix('relative_');results.append(dict(cohort=cohort,n=len(g),representation='基準音声補正後' if col.startswith('relative_') else '補正前',feature=base,feature_ja=N[base],rho=float(rho[j]),abs_rho=float(abs(rho[j])),permutation_p=float((exceed[j]+1)/(B+1))))
 print('[相関完了]',cohort,flush=True)
r=pd.DataFrame(results);p=r.permutation_p.to_numpy();o=np.argsort(p);v=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1].clip(0,1);q=np.empty_like(v);q[o]=v;r['bh_q_all126']=q
r['rank']=r.groupby(['cohort','representation']).abs_rho.rank(method='first',ascending=False).astype(int)
r=r.sort_values(['representation','cohort','rank']);r.to_csv(OUT/'all_correlations.csv',index=False,encoding='utf-8-sig');r[r['rank']<=10].to_csv(OUT/'top10_correlations.csv',index=False,encoding='utf-8-sig')
assert all(sha256(p)==h for p,h in hashes.items())
(OUT/'metadata.json').write_text(json.dumps(dict(features=N,feature_count=len(N),permutations=B,floors=dict(zip(N,map(float,floors))),audio_sha256=hashes,original_3_feature_match=True),ensure_ascii=False,indent=2),encoding='utf-8')
md='''# 音声特徴の相関上位10件：21候補の追加探索

## 範囲と方法

現在の3特徴を含む21個の時間・ポーズ・音量・スペクトル特徴を、旧20名と新8名の回答168件・基準音声28件、計196件から同一定義で再抽出した。元3特徴は以前の抽出値と1e-10以内で一致した。F0、声質、フィラー、文字起こし由来の話速やMFCC全次元は今回の候補に含めておらず、全音声特徴の網羅的上位10ではない。旧20260911の包括的特徴CSVとは一部定義が異なるため混在させていない。

16 kHzモノラル、32 ms窓・10 ms刻み、音量閾値と0.15秒未満の間の結合は保存モデルと同じ。音響スペクトル・RMS・ゼロ交差率は無音も含む全フレーム、発話中dB標準偏差のみ活動フレームを使用。内部ポーズがない場合の平均・最大は0。スペクトル変化量は各フレームのスペクトルをL2正規化した後の隣接フレーム差のL2ノルム平均。周波数系は録音環境にも影響され、知識固有の指標ではない。

補正は各回答について `(回答値−基準値)/(|基準値|+安定化定数)`。定数は旧20名の基準値の絶対値中央値×0.1（下限0.001）。新8名の得点や特徴から定数を選ばない。補正後に6回答を算術平均し、被験者単位で実得点とのSpearman相関を求めた。従来3特徴と同じ定数になる。

順位は相関の絶対値順。負は得点が高いほど特徴値が小さいことを示す。各群・表現の上位10を列挙するが、上位だから有力・有意とは限らない。時間指標などに情報の重複がある。両側置換検定99,999回、21特徴×2表現×3群=126検定全体のBH補正を適用した。探索候補数を増やしたため、以前の18検定補正のqとは異なる。

旧20名は特徴探索に使用済み、合計28名は旧20名を含む。今回の順位で新8名を見て特徴を選ぶなら、新8名も探索用となる。分類精度の保証や新規被験者での再現性の証明ではない。旧・新で実際に同一人物が重複していないことを推測統計の前提とする。
'''
for rep in ['補正前','基準音声補正後']:
 for cohort in ['旧20名','新8名','合計28名']:
  z=r[(r.representation==rep)&(r.cohort==cohort)&(r['rank']<=10)]
  md+=f'\n## {cohort}・{rep}\n\n|順位|特徴|ρ|置換p|補正q|\n|---|---|---|---|---|\n'
  for _,t in z.iterrows():md+=f'|{t["rank"]}|{t.feature_ja}|{t.rho:.3f}|{t.permutation_p:.5f}|{t.bh_q_all126:.5f}|\n'
(OUT/'上位10特徴_追加探索報告.md').write_text(md,encoding='utf-8')
print(r[r['rank']<=10][['cohort','representation','rank','feature_ja','rho','bh_q_all126']].to_string(index=False))
