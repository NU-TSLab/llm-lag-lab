"""Exploratory split audit for one-feature audio classification; local data only."""
from pathlib import Path
import os, sys, json, itertools
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261029/six_step_diagnostics'))
import analyze as a
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

LABELS=['低','中','高']; DATA={}; CACHE={}; ROWS=[]; SELECT=[]
CONFIGS=list(itertools.product(['base','winner'],['participant','answer'],[False,True],[.1,.03,.3]))

def fit_predict(tr,te,cfg):
    vad,unit,relative,c=cfg
    tr=tuple(sorted(tr));te=tuple(sorted(te));key=(tr,te,cfg)
    if key in CACHE: return CACHE[key]
    d=DATA[vad]; train=d[d.participant_id.isin(tr)].copy();test=d[d.participant_id.isin(te)].copy()
    assert not set(tr)&set(te)
    if relative:
        floor=max(float(train.drop_duplicates('participant_id').normal.abs().median())*.1,.001)
        for z in [train,test]:z['x']=(z.x-z.normal)/(z.normal.abs()+floor)
    model=a.m.classifier();model.set_params(**{list(model.named_steps)[-1]+'__C':c})
    if unit=='participant':
        train=train.groupby('participant_id').agg(x=('x','mean'),true_label=('true_label','first'))
        test=test.groupby('participant_id').agg(x=('x','mean'),true_label=('true_label','first'))
    model.fit(train[['x']].to_numpy(),train.true_label)
    p=a.m.probabilities(model,test[['x']].to_numpy())
    if unit=='answer':
        pp=np.array([a.m.aggregate(p[test.participant_id.eq(pid).to_numpy()]) for pid in te])
    else:pp=p
    result=(np.array(LABELS)[pp.argmax(1)],pp)
    CACHE[key]=result
    return result

def truth(ids):return META.loc[list(ids),'true_label'].to_numpy()
def add(name,ids,yp,unit='participant',extra=None):
    for pid,y,p in zip(ids,truth(ids),yp):ROWS.append(dict(experiment=name,unit=unit,participant_id=pid,truth=y,predicted=p,**(extra or {})))

def choose(ids):
    scores=[]
    for ci,cfg in enumerate(CONFIGS):
        yp=[fit_predict([x for x in ids if x!=pid],[pid],cfg)[0][0] for pid in ids]
        scores.append((accuracy_score(truth(ids),yp),f1_score(truth(ids),yp,labels=LABELS,average='macro',zero_division=0),-ci))
    idx=max(range(len(scores)),key=lambda j:scores[j])
    return CONFIGS[idx],scores[idx]

def main():
    global META
    a.r.init();g=a.r.G;j=a.r.F.index('continuous_speech_mean_seconds')
    for name,cfg in [('base',a.BASE),('winner',a.WIN)]:
        v,_=a.r.features(cfg);d=g['d'][['participant_id','question_id','cohort','true_label']].copy()
        d['x']=v[g['aidx'],j];d['normal']=v[g['nidx'],j];DATA[name]=d
        d.to_csv(OUT/(name+'_features.csv'),index=False)
    META=DATA['base'].drop_duplicates('participant_id').set_index('participant_id').sort_index()
    old=META.index[META.cohort=='old20'].tolist();new=META.index[META.cohort=='new8'].tolist();allids=sorted(old+new)
    (OUT/'protocol.json').write_text(json.dumps(dict(configs=CONFIGS,selection='inner participant LOPO accuracy, then fixed-three-class Macro-F1, then listed order',scope='one mean continuous-speech feature; no text; no question correction',warning='all data previously explored; not independent confirmation',vad_base=a.BASE,vad_winner=a.WIN),ensure_ascii=False,indent=2))
    for vad in ['base','winner']:
        cfg=(vad,'participant',False,.1)
        add(vad+'_fixed_old20_to_new8',new,fit_predict(old,new,cfg)[0])
        for group,ids in [('old20',old),('all28',allids)]:
            add(vad+'_fixed_LOPO_'+group,ids,[fit_predict([x for x in ids if x!=pid],[pid],cfg)[0][0] for pid in ids])
    cfg,sc=choose(old);add('old20_inner_selection_to_new8',new,fit_predict(old,new,cfg)[0])
    SELECT.append(dict(experiment='old20_inner_selection_to_new8',heldout='new8',config=json.dumps(cfg),inner_accuracy=sc[0]))
    print('old20 selection',cfg,sc,flush=True)
    for group,ids in [('old20',old),('all28',allids)]:
        for k,pid in enumerate(ids):
            train=[x for x in ids if x!=pid];cfg,sc=choose(train)
            add('nested_LOPO_'+group,[pid],fit_predict(train,[pid],cfg)[0])
            SELECT.append(dict(experiment='nested_LOPO_'+group,heldout=pid,config=json.dumps(cfg),inner_accuracy=sc[0]))
            print(group,k+1,len(ids),cfg,flush=True)
    # Answer-level comparison: same fixed model, different split, no probability aggregation.
    # Labels remain participant labels, not independently rated answer correctness.
    for vad in ['base','winner']:
        d=DATA[vad].reset_index(drop=True)
        for name,folds in [('answer_group_LOPO',[(d.index[d.participant_id!=pid],d.index[d.participant_id==pid]) for pid in allids]),
                           ('answer_old20_to_new8',[(d.index[d.cohort=='old20'],d.index[d.cohort=='new8'])]),
                           ('answer_random_6fold',list(StratifiedKFold(6,shuffle=True,random_state=42).split(d,d.true_label)))]:
            for fi,(tr,te) in enumerate(folds):
                train=d.iloc[tr];test=d.iloc[te];model=a.m.classifier().fit(train[['x']],train.true_label)
                yp=model.predict(test[['x']]);overlap=len(set(train.participant_id)&set(test.participant_id))
                for row,p in zip(test.itertuples(),yp):ROWS.append(dict(experiment=vad+'_'+name,unit='answer',participant_id=row.participant_id,question_id=row.question_id,truth=row.true_label,predicted=p,fold=fi,overlapping_participants=overlap))
    pred=pd.DataFrame(ROWS);pred.to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(SELECT).to_csv(OUT/'selected_conditions.csv',index=False,encoding='utf-8-sig')
    summary=[]
    for name,d in pred.groupby('experiment',sort=False):summary.append(dict(experiment=name,unit=d.unit.iloc[0],n=len(d),correct=int((d.truth==d.predicted).sum()),accuracy=accuracy_score(d.truth,d.predicted),macro_f1=f1_score(d.truth,d.predicted,labels=LABELS,average='macro',zero_division=0),cm=json.dumps(confusion_matrix(d.truth,d.predicted,labels=LABELS).tolist())))
    metrics=pd.DataFrame(summary);metrics.to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
    lines=['# 学習・条件選択・評価の分離検証','',
      '## 対象と方法','',
      '直近の連続発話時間の平均1特徴だけを用いる音声モデルが対象。テキストや旧3特徴の統合モデルを再評価した結果ではない。旧20名120回答、新8名48回答。正解は被験者の得点由来3クラスであり、回答別の内容採点ではない。',
      '被験者モデルは6回答の特徴を先に算術平均する。回答モデルは各回答で学習し、被験者評価時には上位2クラスの確率差（下限0.05）で加重平均する。欠損値の中央値補完、RobustScaler、L2正則化ロジスティック回帰（balanced）を学習側だけでfitする。質問別補正なし。',
      '条件候補は音声検出2設定（従来／過去の最高設定）×学習単位2（被験者／回答）×基準音声相対差補正2（なし／あり）×C3値（0.1,0.03,0.3）の24通り。設定値はprotocol.jsonに記載。相対差の安定化定数もその回の学習側の基準音声中央値から算出。',
      '内側LOPOでAccuracy、同点なら3クラスMacro-F1、さらに同点なら事前に記した候補順で選択。外側評価対象者は内側の学習・補正値算出・条件選択のすべてから除外した。外側28名なら27名内で26名学習／1名検証を回し、条件決定後27名全員で学習して外側1名を推定する。これは役割を分離した交差検証であり、固定した学習群・検証群・評価群の一回限りの3分割とは異なる。',
      '旧20名だけで内側LOPOにより条件選択→20名全員で再学習→追加8名を推定する比較も実施した。今回の選択で追加8名の結果を使っていない。',
      '回答をバラバラにする解釈には、回答単位の被験者LOPOとランダム層化6分割（seed42）を比較。後者は同じ人が学習と評価に混在する参考値であり、未知被験者への性能ではない。分割数・学習数も異なるため差を人物混在だけの因果効果と断定しない。','',
      '## 結果','', '|条件|評価単位|正解数|Accuracy|Macro-F1|','|---|---|---:|---:|---:|']
    for row in metrics.itertuples():lines.append(f'|{row.experiment}|{row.unit}|{row.correct}/{row.n}|{row.accuracy:.1%}|{row.macro_f1:.3f}|')
    lines+=['','## 限界','',
      '28名は過去の探索で繰り返し参照済み。特徴候補やVAD最高設定にも過去の結果が影響するため、今回の入れ子分割でも過去の探索バイアスは消えない。これは今回指定した24候補内の選択手順を点検した探索的再評価であり、完全に未見の被験者による最終確認ではない。',
      '追加8名は低5名・中3名で高が存在しない。回答別評価は個人ラベルとの一致率であり、その回答自体の正誤・理解度の精度ではない。',
      '旧結果との比較は本スクリプトで再現した固定1特徴条件を基準にする。過去の82.1%統合モデルとは特徴・評価設計が異なる。',
      '', '## 再実行','', '`./rakuten-env/bin/python 20261103/separation_validation/run.py`','', '既存データ・コードは変更していない。結果は本フォルダ内のCSV、設定JSONに保存。']
    (OUT/'検証報告.md').write_text('\n'.join(lines)+'\n')
    print(metrics.to_string(index=False),flush=True)
if __name__=='__main__':main()
