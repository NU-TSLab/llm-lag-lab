"""得点範囲・小標本の検証と、原音再抽出による測定経路の点検。"""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,itertools
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.stats import rankdata,spearmanr,mannwhitneyu
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261019/comprehension_models'));import model_utils as m
sys.path.insert(0,str(ROOT/'20261022/evidence_based_improvement'));import compare as base
F=list(m.AUDIO);JA=dict(zip(F,['発声待ち時間','内部発話割合','平均連続発話時間']))
SRC=ROOT/'20261022/onset_fluency_validation'

def extraction(path):
    dest=OUT/'cache'/(m.sha256(Path(path))+'.json')
    if dest.exists():return json.loads(dest.read_text())
    result,qc=m.extract_audio(path); info=sf.info(path)
    obj=dict(path=path,features=result,qc=qc,samplerate=info.samplerate,channels=info.channels,subtype=info.subtype)
    dest.write_text(json.dumps(obj,ensure_ascii=False));return obj

def rho_rows(x,y):
    xx=rankdata(x,axis=1);yy=rankdata(y,axis=1);xx-=xx.mean(1,keepdims=True);yy-=yy.mean(1,keepdims=True)
    den=np.sqrt((xx*xx).sum(1)*(yy*yy).sum(1))
    return np.divide((xx*yy).sum(1),den,out=np.full(len(xx),np.nan),where=den>0)
def tab(cols,rows):return '\n'.join(['|'+'|'.join(cols)+'|','|'+'|'.join(['---']*len(cols))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows])

if __name__=='__main__':
    (OUT/'cache').mkdir(exist_ok=True)
    data=base.dataset(); ids=json.loads((SRC/'private/id_map.json').read_text())
    manifest=pd.read_csv(SRC/'private/source_manifest.csv');manifest.participant_id=manifest.participant_id.map(ids)
    paths=sorted(set(manifest.answer_audio)|set(manifest.normal_audio))
    extracted={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(extraction,paths),1):
            extracted[r['path']]=r
            if i%25==0 or i==len(paths):print('原音再抽出',i,'/',len(paths),flush=True)
    src=pd.read_csv(SRC/'answer_features_168.csv').set_index(['participant_id','question_id'])
    differences=[];infos=[]
    for r in manifest.itertuples():
        for role,path in [('answer',r.answer_audio),('baseline',r.normal_audio)]:
            new=extracted[path];saved=src.loc[(r.participant_id,r.question_id)]
            infos.append(dict(participant_id=r.participant_id,question_id=r.question_id,cohort=r.cohort,role=role,path=path,**{k:new[k] for k in ['samplerate','channels','subtype']},**new['qc']))
            for f in F:
                previous=float(saved[f if role=='answer' else 'normal_'+f]);actual=new['features'][f]
                differences.append(dict(participant_id=r.participant_id,question_id=r.question_id,cohort=r.cohort,role=role,feature=f,saved=previous,reextracted=actual,abs_difference=abs(actual-previous)))
    diff=pd.DataFrame(differences);diff.to_csv(OUT/'reextraction_comparison.csv',index=False,encoding='utf-8-sig')
    info=pd.DataFrame(infos).drop_duplicates(['path','role']);info.to_csv(OUT/'recording_properties.csv',index=False,encoding='utf-8-sig')
    old=data[data.cohort=='old20'];new=data[data.cohort=='new8']
    prep=m.fit_preprocessor(old)
    # 両群に同一の旧20名由来の補正値を適用。
    relative=m.relative(data,prep['speaker_floors']);corrected=m.transform(data,prep,'audio')
    for j,f in enumerate(F):data['relative_'+f]=relative[:,j];data['corrected_'+f]=corrected[:,j]
    # 10/26使用transformが固定モデル前処理と一致するか、旧群学習→新群で照合。
    xa,za=base.transform(old,new,F)
    transform_difference=max(float(np.max(abs(xa-m.transform(old,prep,'audio')))),float(np.max(abs(za-m.transform(new,prep,'audio')))))
    scores=src.reset_index()[['participant_id','question_id','test_score']]
    data=data.merge(scores,on=['participant_id','question_id'],validate='one_to_one')
    featurecols=[prefix+f for prefix in ['', 'normal_','relative_','corrected_'] for f in F]
    people=data.groupby(['participant_id','cohort','true_label','test_score'],as_index=False)[featurecols].mean()
    people.to_csv(OUT/'participant_features.csv',index=False,encoding='utf-8-sig')
    o=people[people.cohort=='old20'].reset_index(drop=True);n=people[people.cohort=='new8'].reset_index(drop=True)
    matched=o[o.test_score.between(n.test_score.min(),n.test_score.max())]
    matched.to_csv(OUT/'old_score_range_matched.csv',index=False,encoding='utf-8-sig')
    groups={'old20':o,'old_range_matched':matched,'new8':n}; correlations=[]
    for name,g in groups.items():
        for prefix in ['','relative_']:
            for f in F:correlations.append(dict(group=name,n=len(g),representation=prefix or 'raw',feature=f,rho=spearmanr(g.test_score,g[prefix+f]).statistic))
    corr=pd.DataFrame(correlations);corr.to_csv(OUT/'matched_correlations.csv',index=False,encoding='utf-8-sig')
    # 旧群から8名、及び低5名・中3名の全組合せ。得点の同値を各部分集合内で順位化。
    uniform=np.array(list(itertools.combinations(range(20),8)))
    low=o.index[o.true_label=='低'].tolist();mid=o.index[o.true_label=='中'].tolist()
    composition=np.array([a+b for a in itertools.combinations(low,5) for b in itertools.combinations(mid,3)])
    subresults=[]
    for condition,index in [('8_of_20',uniform),('low5_middle3',composition)]:
        for prefix in ['','relative_']:
            for f in F:
                vals=rho_rows(o.test_score.to_numpy()[index],o[prefix+f].to_numpy()[index]);vals=vals[np.isfinite(vals)]
                observed=spearmanr(n.test_score,n[prefix+f]).statistic
                subresults.append(dict(condition=condition,combinations=len(index),valid=len(vals),feature=f,representation=prefix or 'raw',new_rho=observed,median=np.median(vals),p025=np.quantile(vals,.025),p975=np.quantile(vals,.975),fraction_le_new=float(np.mean(vals<=observed)),negative_fraction=float(np.mean(vals<0))))
    subsets=pd.DataFrame(subresults);subsets.to_csv(OUT/'old8_subset_distributions.csv',index=False,encoding='utf-8-sig')
    # 回答・基準・相対値の分布差。群比較は被験者を単位とする。
    distributions=[]
    for condition,oo in [('all_old',o),('range_matched',matched)]:
        for prefix in ['','normal_','relative_']:
            for f in F:
                x=oo[prefix+f].to_numpy();y=n[prefix+f].to_numpy();u,p=mannwhitneyu(x,y,alternative='two-sided',method='asymptotic')
                distributions.append(dict(condition=condition,representation=prefix or 'raw',feature=f,old_n=len(x),new_n=len(y),old_median=np.median(x),new_median=np.median(y),cliffs_delta_old_minus_new=2*u/(len(x)*len(y))-1,p=p))
    distr=pd.DataFrame(distributions);ps=distr.p.to_numpy();order=np.argsort(ps);q=np.minimum.accumulate((ps[order]*len(ps)/np.arange(1,len(ps)+1))[::-1])[::-1].clip(0,1);inv=np.empty_like(q);inv[order]=q;distr['bh_q_18']=inv
    distr.to_csv(OUT/'feature_distribution_comparison.csv',index=False,encoding='utf-8-sig')
    audit=pd.read_csv(SRC/'measurement_followup/audit_168.csv');a=src.reset_index().merge(audit[['participant_id','question_id','vad_sensitivity_seconds','word_timing_available']],on=['participant_id','question_id'])
    process=[]
    for cohort,g in a.groupby('cohort'):
        process.append(dict(cohort=cohort,n=len(g),filler_nonzero=int((g.filler_count_proxy>0).sum()),word_timing=int(g.word_timing_available.sum()),unstable_onset=int((g.vad_sensitivity_seconds>.5).sum()),mora_median=g.mora_proxy.median(),active_duration_median=g.active_total.median(),pitch_sources=g.pitch_source.value_counts().to_dict()))
    pd.DataFrame(process).to_csv(OUT/'processing_audit.csv',index=False,encoding='utf-8-sig')
    correction_variation=max(float(np.ptp(people['relative_'+f]-people['corrected_'+f])) for f in F)
    result=dict(people=28,answers=168,files=len(paths),settings=m.SETTINGS,old_fixed_preprocessor=prep,max_reextraction_error=float(diff.abs_difference.max()),reextraction_over_1e8=int((diff.abs_difference>1e-8).sum()),preprocessor_code_difference=transform_difference,question_mean_shift_variation=correction_variation,range_matched_n=len(matched),score_range=[int(n.test_score.min()),int(n.test_score.max())],combinations=[len(uniform),len(composition)])
    (OUT/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    report=['# 旧20名と追加8名：得点構成・測定・補正の比較','',
    '実施日2026-10-28。原音196ファイルから既存3特徴を同じコードで再抽出し、保存値と照合した。外部API・DB接続は行わず、原本・モデル・採点は変更していない。','',
    '## 得点をそろえた比較','',
    f'追加群の得点範囲は{int(n.test_score.min())}～{int(n.test_score.max())}点。旧群で同じ範囲に入るのは{len(matched)}名。旧群範囲内は低2・中6、追加群は低5・中3で、範囲と人数は同じでも得点分布は一致しない。追加群の32点は4名だが旧群では1名で、得点ごとに8名を重複なしで完全対応させることはできない。','',
    tab(['特徴・表現','旧20名','旧群28～52点の8名','追加8名'],[[JA[f]+('（基準補正後）' if prefix else '（補正前）')]+[f'{corr[(corr.group==g)&(corr.representation==(prefix or "raw"))&(corr.feature==f)].iloc[0].rho:+.3f}' for g in groups] for prefix in ['','relative_'] for f in F]),'',
    '各人6回答の算術平均とテスト実得点のSpearman相関。基準音声補正には旧20名から求めた同一の安定化定数を適用。少数標本で相関が不安定になるため、有意/非有意だけで群差を判定しない。','',
    '## 旧群の8名部分集合で起こる変動','',
    '旧20名から8名を選ぶ全125,970組と、旧群の低7名から5名・中6名から3名を選ぶ全420組を調べた。後者はクラス構成は一致するが、得点範囲には28点未満も含まれる。組合せは互いに重複しており、独立した再現実験ではない。','',
    tab(['条件','特徴','旧部分集合の中央値','中央95%範囲','追加群の相関','追加群以下の割合'],[[r.condition,JA[r.feature]+('・補正後' if r.representation=='relative_' else '・補正前'),f'{r.median:+.3f}',f'[{r.p025:+.3f}, {r.p975:+.3f}]',f'{r.new_rho:+.3f}',f'{r.fraction_le_new:.1%}'] for r in subsets.itertuples()]),'',
    '上表の範囲は組合せ分布の百分位範囲で、母集団相関の95%信頼区間ではない。「追加群以下の割合」は記述的な位置であり、群差のp値ではない。差が小標本だけに由来するかを確定する検定ではない。','',
    '## 同じ原音・同じ処理で再抽出した結果','',
    f'回答168件と基準音声28件を共通のextract_audioで再計算した。保存済み3特徴との差の最大は{result["max_reextraction_error"]:.3g}、1e-8を超える比較は{result["reextraction_over_1e8"]}件。基準音声は同じ人の6回答で繰り返し照合している。',
    f'旧20名学習側から補正値を決め、両群に同じものを適用。既存二つの前処理実装の差の最大は{transform_difference:.3g}。各人6問を平均した際の質問補正による共通シフトのばらつきは{correction_variation:.3g}。同じ6問をそろえて平均する条件では、固定質問中央値を引いても得点相関は変わらない。','',
    '同じ計算値が再現されても、息を人声として拾うなど同じ測定誤りを両群で再現する可能性はある。「正しい発声時刻が測れた」ことの証明ではない。録音開始と合図の同期、雑音・小声・発話意図は全件聴取で確定していない。','',
    '## 回答・基準音声・補正後の分布','',
    tab(['対象','表現','特徴','旧中央値','追加中央値','補正q'],[[r.condition,r.representation,JA[r.feature],f'{r.old_median:.3f}',f'{r.new_median:.3f}',f'{r.bh_q_18:.3f}'] for r in distr.itertuples()]),'',
    '被験者単位のMann–Whitney検定（同値を考慮する漸近法）、18比較をBH補正。群内n=8の検出力は低い。相対差は単位が変わるため、補正前後の数値の大きさだけで補正の良し悪しを判断しない。','',
    '## 処理経路・文字起こしの注意','',
    tab(['群','回答数','フィラー候補あり','単語時刻あり','開始設定差>0.5秒'],[[r['cohort'],r['n'],r['filler_nonzero'],r['word_timing'],r['unstable_onset']] for r in process]),'',
    '旧群はaudio_inputsの既存テキスト、新群は20261019の文字起こしを参照しており、元の文字起こし工程は同一とは保証できない。追加群のフィラー候補が全件0でも、実際にフィラーがないとは断定できない。調音速度・フィラー率は逐語性の点検が必要。','',
    '旧群F0は既存pyin結果を再利用し、新群は別時点で抽出。コード上の主要設定（16kHz、2048窓、512ホップ、60～500Hz）は共通だが、本検証で原音再抽出したのは時間3特徴のみ。F0の完全再抽出一致や全ライブラリ版の同一性は未確認。','',
    '## 再現と限界','',
    '実行：`./rakuten-env/bin/python 20261028/cohort_audit/check.py`。numpy/pandas/scipy/librosa/soundfile、既存model_utilsとcompareを使用。','',
    'score.csv由来の得点を維持。既存報告のP027の56/60点不一致は未修正（両値とも今回の28～52点範囲外）。IDが非重複であることと被験者が実際に別人であることの確認は別。全群は過去に探索済み。今回、分類器の再学習や精度の再最適化はしていない。','',
    'audit.jsonに再抽出誤差・補正一致を保存。matched_correlations.csv、old8_subset_distributions.csv、feature_distribution_comparison.csv、processing_audit.csv、recording_properties.csvが数値の根拠。','']
    (OUT/'得点範囲と測定補正_検証報告.md').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False));print(corr.to_string(index=False));print(subsets[subsets.representation=='relative_'].to_string(index=False))
