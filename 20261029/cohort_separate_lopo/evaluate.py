"""Frozen 82.1%-configuration, separate old20 and new8 LOPO; local only.
New8 has no high label: fitted models are binary; missing-class probability is 0.
"""
from pathlib import Path
import os,sys,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261029/six_step_diagnostics'))
import analyze as a
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

def main():
    a.r.init();G=a.r.G;v,qc=a.r.features(a.WIN);assert v is not None
    answers=[];folds=[]
    for cohort in ['old20','new8']:
        pop=np.flatnonzero(G['d'].cohort.eq(cohort))
        for pid in sorted(set(G['who'][pop])):
            tr=pop[G['who'][pop]!=pid];te=pop[G['who'][pop]==pid]
            assert not set(G['who'][tr])&set(G['who'][te])
            x=a.r.prep(v,tr)
            folds.append(dict(evaluation=cohort+'_LOPO',heldout=pid,training_ids=sorted(set(G['who'][tr])),training_labels=sorted(set(G['y'][tr])),train_answers=len(tr),test_answers=len(te)))
            for mode in ['text','audio','fusion']:
                xx=G['text'] if mode=='text' else x if mode=='audio' else np.c_[G['text'],x]
                clf=a.m.classifier().fit(xx[tr],G['y'][tr]);raw=clf.predict_proba(xx[te]);p=np.zeros((len(te),3))
                for j,label in enumerate(clf.classes_):p[:,list(a.m.LABELS).index(label)]=raw[:,j]
                assert np.allclose(p.sum(1),1)
                if cohort=='new8':assert (p[:,2]==0).all()
                answers.extend(a.probrow('frozen_82_1',cohort+'_LOPO',mode,int(i),pp,G['y'][i]) for i,pp in zip(te,p))
    ans=pd.DataFrame(answers);pred=a.aggregate_answers(ans);metrics=a.summarize(pred)
    for ix,row in metrics.iterrows():
        z=pred[(pred.evaluation==row.evaluation)&(pred['mode']==row['mode'])]
        metrics.loc[ix,'macro_f1_present_labels']=f1_score(z.truth,z.predicted,labels=[l for l in a.m.LABELS if l in set(z.truth)],average='macro',zero_division=0)
    previous=pd.read_csv(ROOT/'20261029/six_step_diagnostics/02_predictions.csv');previous=previous[(previous.condition=='winner')&(previous.evaluation=='old20_LOPO')]
    chk=previous.merge(pred[pred.evaluation=='old20_LOPO'],on=['evaluation','mode','participant_id'],suffixes=('_previous','_rerun'),validate='one_to_one')
    assert len(chk)==60 and (chk.predicted_previous==chk.predicted_rerun).all()
    assert np.allclose(chk[['p_low_previous','p_mid_previous','p_high_previous']],chk[['p_low_rerun','p_mid_rerun','p_high_rerun']])
    for name,d in [('answer_predictions',ans),('participant_predictions',pred),('metrics',metrics)]:d.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
    (OUT/'protocol.json').write_text(json.dumps(dict(configuration=a.WIN,model='LR C=.1 balanced L2 max_iter3000; median imputation + RobustScaler',audio_features=a.r.F,text_features=a.r.b.TEXT,aggregation='max(top_probability-second_probability,.05) weighted average of 6 answers',preprocessing='training-only baseline floors and question medians; no heldout participant in fitting',new8_limitation='No high-class training examples; binary low/mid model, high probability 0. Not equivalent to three-class generalization.',old20_reproduction_passed=True,folds=folds),ensure_ascii=False,indent=2))
    lines=['# 最高精度設定を固定した群別LOPO検証','',
      '旧20名は19名学習→1名評価を20回、追加8名は7名学習→1名評価を8回行った。各人6回答を同じ分割に保ち、被験者単位で評価した。設定だけ固定し、モデル係数は各分割の学習データで再学習した。',
      '', '|対象|方式|正解数|Accuracy|Macro-F1（存在するクラス）|中Recall|','|---|---|---:|---:|---:|---:|']
    for row in metrics.itertuples():lines.append(f'|{row.evaluation}|{row.mode}|{row.correct}/{row.n}|{row.accuracy:.1%}|{row.macro_f1_present_labels:.3f}|{row.middle_recall:.1%}|')
    lines.extend(['','## 解釈上の注意','',
      '- 追加8名は低5名・中3名・高0名。追加8名内のモデルは実質的に低・中の二値分類であり、高を識別する能力は評価できない。旧20名の三値分類と精度をそのまま比較しない。',
      '- 以前の旧20名学習→追加8名の統合50.0%とは別の実験。今回の追加8名LOPOは追加群の他7名で学習し、旧20名を学習には使用しない。',
      '- 最高設定は28名の結果から選択済み。今回のLOPOでも設定選択の履歴に評価対象者が関係するため、独立した汎化性能の確認ではなく探索的な診断。',
      '- 欠損クラスの高確率は出力形式を揃えるため0を置いた。学習していない高を0と推定できたという意味ではない。metrics.csvのmacro_f1は3クラス固定で欠損高を0として平均するため、主表は実在クラスの平均を併記した。',
      '- 旧20名の60予測（20名×3手法）の確率・ラベルが前回結果と一致することを確認。前処理と尺度変換は学習側のみ。原音・既存結果は変更していない。',
      '', '## 再実行','', '`./rakuten-env/bin/python 20261029/cohort_separate_lopo/evaluate.py`'])
    (OUT/'群別LOPO_検証報告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(metrics.to_string(index=False));print(pred[pred.evaluation=='new8_LOPO'].pivot(index=['participant_id','truth'],columns='mode',values='predicted').to_string())
if __name__=='__main__':main()
