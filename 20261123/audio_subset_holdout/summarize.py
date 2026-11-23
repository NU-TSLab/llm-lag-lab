"""All conditions, paired improvement/harm, and static figures. No winner refitting."""
from pathlib import Path
import sys,os,json,importlib.util
os.environ['OPENBLAS_NUM_THREADS']='1';sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('subset_runner',HERE/'run.py');r=importlib.util.module_from_spec(sp);sp.loader.exec_module(r)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':10})
SCOPES=['train22_test6','train25_test3','train27_test1'];SHORT=['22名学習／6名評価','25名学習／3名評価','27名学習／1名評価']
METANAMES={n:label for n,sub,label in r.MODELS}

def table(d,cols):
    x=d[cols].copy()
    for c in x:
        if pd.api.types.is_float_dtype(x[c]):x[c]=x[c].map(lambda v:f'{v:.3f}')
    return '| '+' | '.join(x.columns)+' |\n|'+'|'.join(['---']*len(cols))+'|\n'+'\n'.join('| '+' | '.join(map(str,z))+' |' for z in x.itertuples(index=False,name=None))

def main():
    summaries=[];trials=[];persons=[];paired=[];one_split=[]
    for scope in SCOPES:
        a=np.load(HERE/f'{scope}_predictions.npz');p=a['probabilities'];truth=a['truth'];tests=a['test_people'];names=list(a['person_ids']);train=a['train_people'];maj=a['majority'];counts=a['training_class_counts']
        for z in range(len(tests)):
            assert not set(tests[z])&set(train[z]) and len(tests[z])+len(train[z])==28
        assert len({tuple(sorted(t)) for t in tests})==len(tests)
        for k,scheme in enumerate(r.SCHEMES):
            y=truth[:,k];base=p[:,k,0].argmax(-1);majority=np.broadcast_to(maj[:,k,None],y.shape)
            for j,(model,sub,label) in enumerate(r.MODELS):
                prob=p[:,k,j];pred=prob.argmax(-1);acc=(pred==y).mean(1);m=r.ex.metrics(y.ravel(),pred.ravel())
                tcorrect=base==y;correct=pred==y
                harm=int((tcorrect&~correct).sum());rescue=int((~tcorrect&correct).sum())
                mm=r.ex.metrics(y.ravel(),majority.ravel())
                summaries.append(dict(scope=scope,scheme=scheme,model=model,features=';'.join(r.NAMES[i] for i in sub),name_ja=label,
                    folds=len(tests),unique_people=28,**m,split_accuracy_p025=float(np.quantile(acc,.025)),split_accuracy_p975=float(np.quantile(acc,.975)),
                    split_accuracy_sd=float(acc.std()),perfect_splits=int((acc==1).sum()),majority_accuracy=mm['accuracy'],majority_macro_f1=mm['macro_f1'],
                    rescued_events=rescue,harmed_events=harm,net_events=rescue-harm,folds_without_train_high=int((counts[:,k,2]==0).sum()),
                    test_events_unseen_class=int(np.sum(np.take_along_axis(counts[:,k],y,axis=1)==0))))
                paired.append(dict(scope=scope,scheme=scheme,model=model,stable_correct=int((tcorrect&correct).sum()),rescued=rescue,harmed=harm,stable_wrong=int((~tcorrect&~correct).sum())))
                for b in range(len(tests)):
                    trials.append(dict(scope=scope,scheme=scheme,trial=b+1,model=model,correct=int(correct[b].sum()),n_test=len(tests[b]),accuracy=float(acc[b])))
                for i,pid in enumerate(names):
                    select=tests==i;yy=y[select];pr=pred[select]
                    persons.append(dict(scope=scope,scheme=scheme,model=model,participant_id=pid,evaluations=int(select.sum()),accuracy=float((pr==yy).mean()),
                        predicted_low=int((pr==0).sum()),predicted_mid=int((pr==1).sum()),predicted_high=int((pr==2).sum()),
                        rescued=int((~tcorrect&correct)[select].sum()),harmed=int((tcorrect&~correct)[select].sum())))
                # Every prediction for first paired split, not only the best trial.
                for t,i in enumerate(tests[0]):
                    one_split.append(dict(scope=scope,scheme=scheme,trial=1,model=model,participant_id=names[i],truth=r.LABELS[y[0,t]],
                                          predicted=r.LABELS[pred[0,t]],p_low=prob[0,t,0],p_mid=prob[0,t,1],p_high=prob[0,t,2]))
    s=pd.DataFrame(summaries);pp=pd.DataFrame(persons)
    r.csvnew('summary_all_conditions.csv',s);r.csvnew('trial_metrics.csv',trials);r.csvnew('participant_results.csv',pp);r.csvnew('paired_rescue_harm.csv',paired);r.csvnew('first_random_split_predictions.csv',one_split)
    # Main-table convenience: text repeated only once; every nonempty subset retained.
    for scheme in r.SCHEMES:
        rows=[]
        for sub in r.SUBSETS:
            code=''.join(map(str,sub));row={'音声特徴':'＋'.join(r.NAMES[i] for i in sub)}
            for scope,short in zip(SCOPES,SHORT):
                for family,flab in [('audio','音声のみ'),('fusion','統合')]:
                    z=s[(s.scheme==scheme)&(s.scope==scope)&(s.model==family+'_'+code)].iloc[0]
                    row[short+' '+flab+' Accuracy']=z.accuracy;row[short+' '+flab+' MacroF1']=z.macro_f1;row[short+' '+flab+' 中Recall']=z.recall_mid
            rows.append(row)
        r.csvnew(f'comparison_{scheme}.csv',rows)
    # Independent comparison against earlier exact same27/1 fixed3 and ratio-only fits.
    ref=pd.read_csv(r.ROOT/'20261112/item_difficulty_weighting/metrics_final.csv');checks=[]
    for scheme in ['original','weighted_all28','weighted_train_only']:
        for ours,prev in [('text','text'),('audio_012','audio3'),('fusion_012','fusion3'),('audio_2','audio1'),('fusion_2','fusion1')]:
            aa=s[(s.scope=='train27_test1')&(s.scheme==scheme)&(s.model==ours)].iloc[0]
            bb=ref[(ref.scope=='LOPO28')&(ref.scheme==scheme)&(ref.model==prev)].iloc[0]
            assert np.isclose(aa.accuracy,bb.accuracy) and np.isclose(aa.macro_f1,bb.macro_f1)
            assert json.loads(aa.cm)==json.loads(bb.cm)
            checks.append(dict(scheme=scheme,model=ours,previous_exact_confusion_reproduced=True))
    r.jsonnew('previous_result_reproduction.json',checks)
    plot(s);report(s,pp)
    prot=pd.read_csv(HERE/'protected_before.csv');assert all(r.ex.sha(z.path)==z.sha256 for z in prot.itertuples())
    r.jsonnew('summary_validation.json',dict(rows=len(s),trials_saved=len(trials),persons_saved=len(persons),paired_splits_shared=True,
        nonoverlapping_train_test=True,no_duplicate_holdout_each_scope=True,all_persons_evaluated=True,
        previous15_conditions_reproduced=True,protected_sources_unchanged=len(prot)))
    print(s[(s.scheme=='weighted_all28')][['scope','model','accuracy','macro_f1','recall_mid','recall_high']].to_string(index=False))

def abr(model):
    if model=='text':return 'テキストのみ'
    fam,sub=model.split('_');return ('音声：' if fam=='audio' else '統合：')+'＋'.join(['待ち','連続','割合'][int(i)] for i in sub)

def plot(s):
    main=s[s.scheme=='weighted_all28'];names=[m[0] for m in r.MODELS]
    mat=np.array([[100*main[(main.model==m)&(main.scope==sc)].iloc[0].accuracy for sc in SCOPES] for m in names])
    fig,ax=plt.subplots(figsize=(9,10.5),layout='constrained');im=ax.imshow(mat,vmin=0,vmax=100,cmap='YlGnBu',aspect='auto')
    ax.set_xticks(range(3),['22名／6名\n1,000分割','25名／3名\n1,000分割','27名／1名\n全28分割']);ax.set_yticks(range(15),[abr(m) for m in names]);ax.set_title('音声3特徴の全組合せ比較 再採点後3分類')
    for i in range(15):
        for j in range(3):ax.text(j,i,f'{mat[i,j]:.1f}%',ha='center',va='center',color='white' if mat[i,j]>65 else 'black')
    fig.colorbar(im,ax=ax,label='Accuracy（%）');fig.supxlabel('待ち＝発声待ち時間、連続＝平均連続発話時間、割合＝内部発話割合\n28名・168回答。各列で全条件が同じ分割。再採点配点は全28名から作成した探索評価。',fontsize=9)
    savefig(fig,'図1_全7組合せ_学習人数別精度')
    for sc,short in zip(SCOPES,SHORT):
        fig,axes=plt.subplots(5,3,figsize=(15,18),layout='constrained')
        for ax,m in zip(axes.flat,names):
            z=main[(main.scope==sc)&(main.model==m)].iloc[0];cm=np.array(json.loads(z.cm));norm=np.divide(cm,cm.sum(1,keepdims=True),out=np.zeros((3,3),float),where=cm.sum(1,keepdims=True)>0)
            ax.imshow(norm,vmin=0,vmax=1,cmap='Blues')
            for i in range(3):
                for j in range(3):ax.text(j,i,f'{cm[i,j]:,}\n{norm[i,j]*100:.1f}%',ha='center',va='center',color='white' if norm[i,j]>.55 else 'black',fontsize=10)
            ax.set_xticks(range(3),r.LABELS);ax.set_yticks(range(3),r.LABELS);ax.set(xlabel='推定',ylabel='正解',title=f'{abr(m)}\nAccuracy {z.accuracy*100:.1f}%  Macro-F1 {z.macro_f1:.3f}')
        fig.suptitle(f'再採点後 {short} 全15条件の混同行列',fontsize=17)
        fig.supxlabel('数値は延べ評価件数（同じ人を繰り返し評価）、割合は各正解クラス内の比率。\n27名／1名のみ1人1回。旧20名と追加8名を混ぜた評価であり、新規群への外部評価ではない。',fontsize=11)
        savefig(fig,f'混同行列_{sc}_全15条件')

def savefig(fig,name):
    for ext in ['png','pdf']:fig.savefig(r.new(f'{name}.{ext}'),dpi=240,bbox_inches='tight')
    plt.close(fig)

def report(s,people):
    primary=s[s.scheme=='weighted_all28'];tables=[]
    for sc,short in zip(SCOPES,SHORT):
        z=primary[primary.scope==sc].copy();z['Accuracy']=z.accuracy.map(lambda v:f'{100*v:.1f}%');z['Macro-F1']=z.macro_f1
        z['中Recall']=z.recall_mid.map(lambda v:f'{100*v:.1f}%');z['高Recall']=z.recall_high.map(lambda v:f'{100*v:.1f}%')
        z['条件']=z.name_ja
        tables.append('## '+short+' の全条件\n\n'+table(z,['条件','Accuracy','Macro-F1','中Recall','高Recall']))
    best=[]
    for scheme in r.SCHEMES:
        for sc,short in zip(SCOPES,SHORT):
            z=s[(s.scheme==scheme)&(s.scope==sc)];b=z[z.model=='text'].iloc[0]
            for fam in ['audio','fusion']:
                a=z[z.model.str.startswith(fam+'_')].sort_values(['accuracy','macro_f1'],ascending=False).iloc[0]
                best.append(dict(採点=scheme,評価=short,方式='音声のみ' if fam=='audio' else '統合',最高条件=a.features,Accuracy=f'{100*a.accuracy:.1f}%',MacroF1=a.macro_f1,中Recall=f'{100*a.recall_mid:.1f}%',テキストAccuracy=f'{100*b.accuracy:.1f}%'))
    comparison=pd.DataFrame(best);r.csvnew('best_observed_by_scope_and_scheme.csv',comparison)
    txt=f'''# 音声3特徴の全組合せと学習人数の比較

## 明らかにしたこと

発声待ち時間 平均連続発話時間 内部発話割合のうち、どの組合せが分類に役立つか、学習人数を22名 25名 27名と変えると結果がどう変わるかを調べた。3特徴の空集合を除く全7組合せを音声のみとテキスト統合で比較し、テキスト単独を含めた15条件を評価した。

主評価は直近の難易度重み付き再採点による3分類。全28名から作った配点を固定した記述的評価である。以前の結果との比較用に通常採点、配点計算への評価対象者の影響を点検するため学習者のみで配点を作る条件も同じ分割で評価した。採点方式間では正解ラベルが変わるため、精度の大小をそのまま改善とは呼ばない。

## 検証方法と目的

1. 被験者単位の無作為ホールドアウトを用いた。22名学習6名評価と25名学習3名評価は各1,000通りの重複しない評価者集合を固定乱数で選んだ。クラスで層別化していない。27名学習1名評価はランダム順に全28名を1回ずつ除外し、LOPOと同じ評価とした。1回だけの分割の偶然に左右されないための反復であり、1,000回を独立した1,000人とは扱わない。
2. 各試行で15条件すべてに同じ学習者と評価者を用いた。評価者の6回答はすべて評価側に残し、学習側には1件も入れない。重複させないのは各試行内の学習と評価、および同じ評価者集合の重複であり、異なる試行で同じ人を再評価することはある。
3. 特徴抽出と分類器を固定し、特徴の組合せだけを変えた。過去のRMSエネルギーVAD設定 alpha0.425 cap25dB shift1dB gap0.20秒 min0.08秒の特徴を再利用した。このVAD設定は既に28名で探索されたもので、今回の評価も完全な未使用データによる評価ではない。
4. 各回答の音声値から同じ人の基準音声値を引き、|基準値|+εで割った。ε=max(学習者の|基準値|中央値×0.1,0.001)とした。質問ごとの学習者中央値を差し引き、欠測は学習者中央値で補完し、学習者中央値と四分位範囲によるRobustScalerで尺度をそろえた。評価者の値で補正統計量を学習しない。
5. 多クラスロジスティック回帰のL2正則化 C0.1を全条件で固定した。少数クラスを無視しにくくするため学習側で存在するクラスを均等に重視する重みを付けた。未出現クラスの予測確率は0とし、その分割を除外しない。最大反復3,000回で収束を確認した。テキストは従来の文章難易度と専門語彙難易度の2特徴。統合はテキストと選択した音声特徴を同じ分類器へ入力する特徴量統合であり、別モデルの確率混合ではない。
6. 各回答の低中高の確率を求め、上位2確率差と0.05の大きい方を重みとして1人6回答を加重平均し、最大確率のクラスを最終判定した。集約方法は変更していない。
7. 正解率に加えMacro-F1 各クラスRecall 同じ試行のテキストに対する救済と悪化件数を算出した。1,000分割の正解率2.5〜97.5パーセンタイルは分割によるばらつきであって、母集団精度の95%信頼区間ではない。27名1名の各試行精度は0か100%なので、全28名合算を主に読む。

## 採点基準

- weighted_all28 主評価。既存の再採点点数を変更せず使用。正答率p=(正解者数+1)/(28+2)、配点は1/pを合計100点へ正規化。36点未満を低、36〜56点未満を中、56点以上を高。人数は低19名 中7名 高2名。
- original 補助評価。正式な通常採点4点×正解数と従来の同じ境界を使用。人数は低12名 中9名 高7名。
- weighted_train_only 感度分析。配点をその試行の学習者だけから計算し、その共通配点で学習者と評価者の得点とラベルを決定する。評価者の正誤は配点推定には使わず、正解ラベル算出にのみ使う。試行によって同じ人の正解ラベルが変わり得る別評価である。

再採点では高が2名しかいないため、無作為分割で高が学習に入らない場合がある。その試行も残し、件数をsummary_all_conditions.csvに記録した。多数派だけを答える基準精度も併記した。

{chr(10).join(tables)}

## 各採点方式で観測した最高条件

次の条件は今回試した範囲で最も高いAccuracyの候補であり、未知被験者に対する最適条件を証明したものではない。同率はMacro-F1順で表示したが、全条件の値も保存している。

{table(comparison,list(comparison.columns))}

## 結果の解釈

再採点後の統合では、発声待ち時間と平均連続発話時間の2特徴が22名 25名 27名学習のいずれでも最高だった。正解率は76.0% 77.3% 78.6%で、3特徴統合の73.2% 73.8% 75.0%を上回った。ただし27名学習の2特徴統合は低19/19名 中1/7名 高2/2名であり、中の識別は弱い。3特徴統合からの1名の上積みは高の回復である。

音声のみの最高は、22名学習では待ち時間と平均連続発話時間、25名と27名学習では待ち時間単独だった。待ち時間単独と2特徴統合は27名学習で同じ78.6%だが、Macro-F1は0.607と0.583であり、誤り方は同じではない。高い相関を持つ平均連続発話時間だけを使えば分類精度も最高になるわけではない。

通常採点の27名学習では3特徴統合82.1%が2特徴統合78.6%を上回ったため、内部発話割合が一般に不要とは言えない。さらに学習側だけで配点を作った2特徴統合は70.8% 69.5% 67.9%で、全28名配点とは正解ラベルも異なる。精度差をすべて情報漏れによる上振れ量と扱わず、採点とラベル分布への依存性として読む。

今回の最高条件は次の検証候補であり、同じ28名で選んだ後の未知者性能ではない。採点基準 特徴 補正 分類器 集約を固定した後、未使用の被験者で改善悪化を確認する必要がある。

## 読み取り上の注意

正解率が高くても、中や高をほとんど正解しない条件を優れた分類とはしない。特に再採点の多数派である低だけを予測しても全28名の67.9%になる。Macro-F1とクラス別Recallで、どのクラスが改善したかを見る必要がある。

3特徴から1つ除いた比較は、異なる入力でモデルを再学習した比較である。性能変化は、その特徴を使うことの予測上の影響であり、理解度に対する因果効果ではない。特徴を増やすと正則化下の他の係数や6回答の重みも変わる。

学習人数を増やした場合も、評価集合が6名から3名や1名へ変わるため、同じ1回の評価精度を直結させない。反復の全体傾向として比較する。いずれも旧20名と追加8名を混ぜた評価で、旧20名だけから追加8名を推定する外部群評価ではない。

## 成果物

- summary_all_conditions.csv 全135条件の指標と混同行列。
- comparison_weighted_all28.csv 再採点後の全7組合せを学習人数別に並べた表。
- participant_results.csv 被験者別の正解率と救済悪化件数。
- first_random_split_predictions.csv 各評価条件の最初の1回の全判定。最良分割の抜粋ではない。
- splits.csv すべての学習者と評価者の匿名ID。
- 各scopeのpredictions.npz すべての予測確率とラベル。
- 図1 全組合せの正解率比較。各学習人数別の混同行列はPNGとPDF。

## 再実行

```bash
./rakuten-env/bin/python -B 20261123/audio_subset_holdout/run.py --trials 1000 --workers 6
./rakuten-env/bin/python -B 20261123/audio_subset_holdout/summarize.py
```

同名の成果物は上書き拒否する。元音声 再採点得点 元ラベル 過去結果は変更しない。既存の前処理と分類器を再利用し、外部APIやDBは使用していない。
'''
    with r.new('音声特徴全組合せ_学習人数別_検証報告.md').open('x',encoding='utf-8') as f:f.write(txt)

if __name__=='__main__':main()
