"""Train old20 only, infer new8 using mean continuous activity duration alone."""
from pathlib import Path
import os,sys,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261029/six_step_diagnostics'))
import analyze as a
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties

def predict(bundle,frame):
    f=bundle['feature'];x=frame[f].to_numpy(float)
    if bundle['correction']=='baseline_relative':
        n=frame['normal_'+f].to_numpy(float);x=(x-n)/(abs(n)+bundle['floor'])
    work=frame[['participant_id','question_id']].copy();work['x']=x
    if bundle['unit']=='participant_first':
        xx=work.groupby('participant_id').x.mean().to_frame();p=a.m.probabilities(bundle['pipeline'],xx.to_numpy())
        return xx.index.tolist(),p,None
    p=a.m.probabilities(bundle['pipeline'],x[:,None]);answer=work.copy()
    for j,l in enumerate(['low','mid','high']):answer['p_'+l]=p[:,j]
    ids=sorted(work.participant_id.unique());pp=np.array([a.m.aggregate(p[work.participant_id.eq(pid).to_numpy()]) for pid in ids])
    return ids,pp,answer

def main():
    a.r.init();G=a.r.G;v,_=a.r.features(a.WIN);j=a.r.F.index('continuous_speech_mean_seconds');f=a.r.F[j]
    d=G['d'][['participant_id','question_id','cohort','true_label']].copy();d[f]=v[G['aidx'],j];d['normal_'+f]=v[G['nidx'],j]
    train=d[d.cohort=='old20'].copy();test=d[d.cohort=='new8'].copy()
    assert train.participant_id.nunique()==20 and test.participant_id.nunique()==8
    assert len(train)==120 and len(test)==48 and not set(train.participant_id)&set(test.participant_id)
    truths=test.groupby('participant_id').true_label.first();floor=max(np.median(abs(train['normal_'+f]))*.1,.001)
    rows=[];ms=[];answers=[];coeff=[]
    for unit in ['answer_first','participant_first']:
        for correction in ['raw','baseline_relative']:
            name=unit+'_'+correction;x=train[f].to_numpy()
            if correction=='baseline_relative':x=(x-train['normal_'+f].to_numpy())/(abs(train['normal_'+f].to_numpy())+floor)
            z=train[['participant_id','true_label']].copy();z['x']=x
            if unit=='participant_first':z=z.groupby('participant_id').agg(x=('x','mean'),true_label=('true_label','first')).reset_index()
            clf=a.m.classifier().fit(z[['x']].to_numpy(),z.true_label)
            bundle=dict(feature=f,unit=unit,correction=correction,floor=float(floor),question_correction=False,pipeline=clf,vad=a.WIN,training_participants=sorted(train.participant_id.unique()),classes=a.m.LABELS.tolist(),aggregation='confidence weighted probabilities' if unit=='answer_first' else 'mean feature before classification')
            joblib.dump(bundle,OUT/(name+'.joblib'));ids,p,ap=predict(bundle,test)
            ii,check,_=predict(joblib.load(OUT/(name+'.joblib')),test);assert ids==ii and np.allclose(p,check)
            yp=a.m.LABELS[p.argmax(1)];y=truths.loc[ids].to_numpy()
            ms.append(dict(condition=name,training_rows=len(z),**a.metrics(y,yp)))
            for pid,yy,pr,pp in zip(ids,y,yp,p):rows.append(dict(condition=name,participant_id=pid,truth=yy,predicted=pr,p_low=pp[0],p_mid=pp[1],p_high=pp[2]))
            if ap is not None:ap['condition']=name;answers.append(ap)
            for label,c,b in zip(clf.classes_,clf[-1].coef_,clf[-1].intercept_):coeff.append(dict(condition=name,label=label,coefficient_standardized=float(c[0]),intercept=float(b)))
    metrics=pd.DataFrame(ms);pred=pd.DataFrame(rows)
    for name,df in [('metrics',metrics),('participant_predictions',pred),('answer_probabilities',pd.concat(answers)),('coefficients',pd.DataFrame(coeff)),('input_features_168',d)]:df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';fontManager.addfont(font);plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':13,'pdf.fonttype':42})
    fig,axs=plt.subplots(2,2,figsize=(10,9))
    for ri,(unit,label) in enumerate([('answer_first','回答で学習→確率を集約'),('participant_first','6回答の特徴平均→学習')]):
      for ax,cor,title in zip(axs[ri],['raw','baseline_relative'],['補正なし','基準音声補正あり']):
        rr=metrics[metrics.condition==unit+'_'+cor].iloc[0];cm=np.array(json.loads(rr.cm));ax.imshow(cm,cmap='Blues',vmin=0,vmax=5)
        for (i,k),n in np.ndenumerate(cm):ax.text(k,i,str(n),ha='center',va='center',fontsize=24,color='white' if n>=3 else '#222')
        ax.set_xticks(range(3),['低','中','高']);ax.set_yticks(range(3),['低','中','高']);ax.set_xlabel('推定ラベル');ax.set_ylabel('正解ラベル');ax.set_title(f'{label}・{title}\n正解率 {rr.accuracy:.1%}（{rr.correct}/8名）',fontsize=12)
    fig.suptitle('連続発話時間の平均のみ：旧20名で学習→新8名を推定',fontsize=16)
    fig.text(.5,.02,'全条件で入力は連続発話時間の平均1特徴のみ、質問別補正なし。新8名は低5名・中3名・高0名。\n新8名は今回の学習・調整に使用しないが、VAD設定は過去に28名の結果から選択済み。',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.08,1,.94])
    for ext in ['png','pdf']:fig.savefig(OUT/('連続発話時間のみ_新8名推定.'+ext),dpi=250,bbox_inches='tight')
    plt.close(fig)
    lines=['# 連続発話時間の平均1特徴による旧20名学習・新8名推定','',
      '## 方法','',
      '主比較は従来と同じ回答単位学習。旧20名の120回答を用い、各回答の平均連続発話時間（VADの活動区間長の平均）だけをロジスティック回帰へ入力した。回答には被験者の低・中・高ラベルを付与した。新8名48回答の確率を求め、各人の6回答を確率上位2クラスの差（下限.05）を重みとする加重平均で集約した。',
      '補助比較では6回答の特徴値を先に算術平均し、旧20名の20行で学習、新8名の8行で推定した。「音声内の活動区間長の平均」と「6回答間の特徴の平均」を区別する。',
      'VADは82.1%設定（alpha=.425、cap25、shift+1、間の結合.20秒、最小活動長.08秒）。L2正則化LR C=.1、balanced、RobustScaler、中央値補完、seed42。質問別中央値補正は全条件で使用せず、補正なし／基準音声相対差だけを比較した。テキスト・得点・他の音声特徴は入力しない。ラベルは既存のscoreクラスを使用。',
      f'相対差=(回答−基準)/(|基準|+floor)。floor={floor:.10f}で旧20名の基準値絶対値中央値×.1（下限.001）から算出。尺度変換・係数は旧20名のみで学習。新8名でCや閾値を調整していない。モデル再読込後の確率一致を確認。',
      '', '## 結果','', '|学習・集約方式|基準音声補正|正解数|Accuracy|Macro-F1（3クラス固定）|中Recall|','|---|---|---:|---:|---:|---:|']
    for rr in metrics.itertuples():lines.append(f'|{"回答で学習→確率集約" if rr.condition.startswith("answer_first") else "6回答の特徴平均→学習"}|{"なし" if rr.condition.endswith("raw") else "あり"}|{rr.correct}/8|{rr.accuracy:.1%}|{rr.macro_f1:.3f}|{rr.middle_recall:.1%}|')
    lines+=['','## 結果の解釈','',
      '補正なしでは、回答ごとに分類して確率をまとめる場合4/8に対して、6回答の特徴を先に平均し被験者単位で学習すると7/8だった。後者は低5名全員と中2名が正解し、P025（中）だけを高に誤分類した。回答ごとのばらつきを先にまとめ、被験者ラベルと学習単位を一致させる方法が、このデータでは有効だった可能性がある。ただし学習行数・集約の順序も変わるため、平均化だけを原因と断定しない。',
      '基準音声相対差補正後は両方式とも3/8で、今回の1特徴モデルでは補正なしを上回らなかった。補正が一般的に無効という意味ではない。7/8は今回の4条件の比較で得られた探索候補であり、新規データで87.5%を保証しない。',
      '', '## 注意点','',
      '- 正解は低5名・中3名・高0名。高の識別能力はこの8名では確認できない。3クラス固定Macro-F1は未出現高を0として平均する。',
      '- 82.1%設定は過去に全28名を見て選ばれたため、新8名でモデル係数を学習していなくても完全な独立検証ではない。',
      '- 新8名内で連続発話時間と得点の順位が一致していても、旧20名から学んだ低・中・高の区切りがそのまま新8名に当てはまるとは限らない。',
      '- 前回の3音声特徴モデルは質問別補正を含む。今回との精度差を特徴数の違いだけに帰属させない。',
      '- joblibは信頼できるこの実験の出力のみロードする。各モデルに特徴名、補正定数、VAD設定、学習IDを保存。音声を直接入れる汎用CLIではなく、抽出済み特徴に対するモデル。',
      '', '## 再実行','', '`./rakuten-env/bin/python 20261029/run_mean_only/evaluate.py`']
    (OUT/'検証報告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(metrics.to_string(index=False));print(pred.pivot(index=['participant_id','truth'],columns='condition',values='predicted').to_string())
if __name__=='__main__':main()
