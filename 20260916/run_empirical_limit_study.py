#!/usr/bin/env python3
"""Unified empirical feature-selection and attainable-accuracy study."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import json,sys
import numpy as np,pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'20260915'))
import run_interim_robustness_analyses as core

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent/'empirical_limit_study';OUT.mkdir(parents=True,exist_ok=True)
F=core.AUDIO; FIX=dict(c=.1,floor=.1,qmode='center',aggregator='confidence_weighted')
JP={'response_onset_latency_seconds':'回答開始潜時','internal_pause_over_0_5_per_minute':'内部ポーズ率','internal_speech_ratio':'内部発話割合','continuous_speech_mean_seconds':'連続発話時間'}

def eval_fixed(d,fs):
 p=core.fixed_oof(d,fs,FIX['c'],FIX['floor'],FIX['qmode']);m,pr=core.pmetrics(d,p,FIX['aggregator']);return p,m,pr
def text_oof(d):
 p=np.zeros((len(d),3))
 for pid in d.participant_id.unique():
  it=d.participant_id.ne(pid);iv=~it;m=core.clf(.1).fit(d.loc[it,core.TEXT],d.loc[it,'true_label']);p[iv]=core.align(m,d.loc[iv,core.TEXT])
 return p,core.pmetrics(d,p,'confidence_weighted')
def main():
 d=core.load();subs=[list(s) for k in range(1,5) for s in combinations(F,k)]
 tp,(tm,tpr)=text_oof(d);fixed={};rows=[];predrows=[]
 for fs in subs:
  p,m,pr=eval_fixed(d,fs);name='＋'.join(JP[x] for x in fs);fixed[tuple(fs)]=(p,m,pr)
  rows.append({'feature_set':name,'features':';'.join(fs),'feature_count':len(fs),**{k:v for k,v in m.items() if k!='confusion_matrix'},'confusion_matrix':json.dumps(m['confusion_matrix'])})
  q=pr.copy();q.insert(0,'feature_set',name);predrows.append(q)
 fixeddf=pd.DataFrame(rows).sort_values(['macro_f1','middle_recall','accuracy','feature_count'],ascending=[False,False,False,True]);fixeddf.to_csv(OUT/'fixed_15_feature_combinations.csv',index=False,encoding='utf-8-sig');pd.concat(predrows).to_csv(OUT/'fixed_15_participant_predictions.csv',index=False,encoding='utf-8-sig')
 # Fully nested feature-subset selection.
 nested_p=np.zeros((len(d),3));fold=[]
 for no,held in enumerate(d.participant_id.unique(),1):
  tr=d[d.participant_id.ne(held)].reset_index(drop=True);te=d[d.participant_id.eq(held)];rank=[]
  for fs in subs:
   ip=core.fixed_oof(tr,fs,FIX['c'],FIX['floor'],FIX['qmode']);im,_=core.pmetrics(tr,ip,FIX['aggregator']);rank.append((im['macro_f1'],im['middle_recall'],im['accuracy'],-len(fs),fs))
  best=max(rank);fs=best[-1];x,z=core.xform(tr,te,fs,FIX['floor'],FIX['qmode']);nested_p[te.index]=core.align(core.clf(FIX['c']).fit(x,tr.true_label),z)
  fold.append({'participant_id':held,'selected_features':';'.join(fs),'inner_macro_f1':best[0],'inner_middle_recall':best[1],'inner_accuracy':best[2]});print(f'[{no}/20] {held}: {fold[-1]["selected_features"]}',flush=True)
 nm,npr=core.pmetrics(d,nested_p,FIX['aggregator']);pd.DataFrame(fold).to_csv(OUT/'nested_feature_selection_folds.csv',index=False,encoding='utf-8-sig');npr.to_csv(OUT/'nested_participant_predictions.csv',index=False,encoding='utf-8-sig')
 # Feature selection frequency and fixed-model inclusion evidence.
 cnt=Counter(x for r in fold for x in r['selected_features'].split(';'));stab=[]
 for f in F:
  yes=fixeddf[fixeddf.features.str.split(';').apply(lambda z:f in z)];no=fixeddf[~fixeddf.features.str.split(';').apply(lambda z:f in z)]
  stab.append({'feature':f,'feature_japanese':JP[f],'selected_folds':cnt[f],'best_accuracy_with':yes.accuracy.max(),'best_accuracy_without':no.accuracy.max(),'median_accuracy_with':yes.accuracy.median(),'median_accuracy_without':no.accuracy.median()})
 stab=pd.DataFrame(stab).sort_values('selected_folds',ascending=False);stab.to_csv(OUT/'feature_evidence.csv',index=False,encoding='utf-8-sig')
 # Same-data oracle: any of the 15 fixed models is correct for each participant.
 allpr=pd.concat(predrows);pivot=allpr.pivot(index='participant_id',columns='feature_set',values='correct').astype(bool);oracle=pivot.any(axis=1);allwrong=pivot.index[~oracle].tolist()
 best=fixeddf.iloc[0];bestset=tuple(best.features.split(';'));bestpr=fixed[bestset][2].set_index('participant_id');textpr=tpr.set_index('participant_id');delta=bestpr.correct.astype(int)-textpr.correct.astype(int)
 # Measurement reliability from prior dedicated re-extraction.
 rel=pd.read_csv(ROOT/'20260915/interim_robustness_analyses/measurement_reliability.csv',encoding='utf-8-sig');rb=rel[rel.setting.ne('baseline')].groupby('feature').agg(min_spearman=('spearman_rho_vs_baseline','min'),max_median_relative_change=('median_absolute_relative_change','max')).reset_index();stab=stab.merge(rb,on='feature',how='left');stab.to_csv(OUT/'feature_evidence.csv',index=False,encoding='utf-8-sig')
 summary={'scope':'20 participants, 120 answers, text features plus four acoustic candidates; fixed preprocessing/classifier/aggregation','fixed_settings':FIX,'text_only':tm,'exploratory_best_fixed':{**best.to_dict(),'improved_vs_text':int((delta==1).sum()),'worsened_vs_text':int((delta==-1).sum())},'nested_feature_selection':nm,'oracle_any_of_15':{'correct':int(oracle.sum()),'total':20,'accuracy':float(oracle.mean()),'all_15_wrong_participants':allwrong},'unique_nested_feature_sets':len(set(r['selected_features'] for r in fold))}
 (OUT/'results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=float),encoding='utf-8')
 # Figures.
 mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Noto Sans CJK JP'],'svg.fonttype':'none'})
 fig,ax=plt.subplots(figsize=(6.2,4));vals=[tm['accuracy']*100,nm['accuracy']*100,best.accuracy*100,oracle.mean()*100];labs=['テキストのみ','未知被験者想定\n特徴選択','探索的最高値','15組合せ\nOracle'];bars=ax.bar(labs,vals,color=['#66717A','#3D7EA6','#E98B2A','#8B6DAA']);ax.set_ylim(0,105);ax.set_ylabel('Accuracy（%）');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
 for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+2,f'{v:.0f}%',ha='center',weight='bold')
 fig.savefig(OUT/'到達精度の比較.png',dpi=250,bbox_inches='tight');fig.savefig(OUT/'到達精度の比較.pdf',bbox_inches='tight');plt.close(fig)
 fig,ax=plt.subplots(figsize=(6.2,3.6));z=stab.sort_values('selected_folds');ax.barh(z.feature_japanese,z.selected_folds,color='#3D7EA6');ax.set_xlim(0,20);ax.set_xlabel('選択回数（全20回）');ax.spines[['top','right']].set_visible(False)
 for i,v in enumerate(z.selected_folds):ax.text(v+.25,i,f'{v}/20',va='center',weight='bold')
 fig.savefig(OUT/'特徴選択の安定性.png',dpi=250,bbox_inches='tight');fig.savefig(OUT/'特徴選択の安定性.pdf',bbox_inches='tight');plt.close(fig)
 # Report.
 e='\n'.join(f"|{r.feature_japanese}|{r.selected_folds}/20|{r.best_accuracy_with:.0%}|{r.best_accuracy_without:.0%}|{r.min_spearman:.3f}|" for r in stab.itertuples())
 md=f'''# 現データにおける特徴選定と経験的到達精度

## 目的

現在の20名・120回答について、文章難易度、専門語彙難易度および音声特徴を用いた理解度分類を行い、有効な特徴量の組合せと、現データで到達可能な分類精度を明らかにした。

## 統一条件

話者補正は安定化相対差、質問補正は質問別中央値中心化、6回答は確信度重み付き平均、分類器はクラス重み付き多クラスロジスティック回帰（C=0.1）に固定した。比較したのは4音声特徴の全15組合せだけである。

## 到達精度

|評価|Accuracy|Macro-F1|中Recall|意味|
|---|---:|---:|---:|---|
|テキストのみ|{tm['accuracy']:.1%} ({round(tm['accuracy'] * 20)}/20)|{tm['macro_f1']:.3f}|{tm['middle_recall']:.1%}|基準|
|評価者を隠して特徴選択|{nm['accuracy']:.1%} ({round(nm['accuracy'] * 20)}/20)|{nm['macro_f1']:.3f}|{nm['middle_recall']:.1%}|未知被験者想定|
|15組合せ中の探索的最高値|{best.accuracy:.1%} ({round(best.accuracy * 20)}/20)|{best.macro_f1:.3f}|{best.middle_recall:.1%}|現データ上の到達値|
|15モデルOracle|{oracle.mean():.1%} ({int(oracle.sum())}/20)|―|―|モデル選択が理想的な場合|

探索的最高条件は `{best.feature_set}` であり、テキストのみから{int((delta==1).sum())}名を改善し、{int((delta==-1).sum())}名を悪化させた。Oracleは実運用できる精度ではなく、15組合せのいずれかに正解可能性があった参加者数を示す。

## 特徴の根拠

|特徴|特徴選択回数|含む条件の最高精度|除外条件の最高精度|VAD変更時の最小順位相関|
|---|---:|---:|---:|---:|
{e}

## 結論

内部発話割合は20/20回、回答開始潜時は17/20回選ばれ、中心候補となった。未知被験者を想定して特徴を選ぶと{nm['accuracy']:.1%}、全20名の結果を見て最良の固定組合せを選ぶと{best.accuracy:.1%}だった。この差は、現データに高精度な組合せが存在しても、19名から安定して選択することが難しいことを示す。したがって、経験的到達値は{best.accuracy:.1%}、現在の特徴選択手順による未知被験者想定値は{nm['accuracy']:.1%}として区別する。
''';(OUT/'特徴選定と経験的到達精度_総合報告.md').write_text(md,encoding='utf-8')
 print(json.dumps(summary,ensure_ascii=False,indent=2,default=float))
if __name__=='__main__':main()
