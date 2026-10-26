from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
P=json.loads((OUT/'protocol.json').read_text());names=P['features'];FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Noto Sans CJK JP','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
METHOD={'text':'テキスト単独','fixed3_audio':'従来3特徴・音声','fixed3_fusion':'従来3特徴・統合','nested_audio':'特徴選択込み・音声','nested_fusion':'特徴選択込み・統合','nested_text_or_fusion':'音声不使用も選択可能','exploratory_best_audio':'探索的最高・音声','exploratory_best_fusion':'探索的最高・統合','majority':'学習側最多クラス','question_majority':'質問別学習側最多クラス'}
def feature_text(s):return '＋'.join(names[f] for f in str(s).split('|') if f in names) or '音声なし'
def mdtable(columns,rows):return '\n'.join(['|'+'|'.join(columns)+'|','|'+'|'.join(['---']*len(columns))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows])
report=['# 28名・168回答のLOPO特徴探索と採用判断','',
'実施日：2026-10-26。被験者単位と回答単位を別の学習目標として、両方を検証した。既存データとモデルは変更せず、ローカルで計算。','',
'## 検証設計','',
'- 被験者単位：テスト総得点による低・中・高を各回答へ与えて学習し、6回答の確率を既存の確信度加重平均で集約。独立した評価単位は28名。',
'- 回答単位：AIによる回答内容の暫定採点を学習・評価に使用し、回答ごとに予測。168回答は28名に従属する。',
'- 外側で1名を除外し、残り27名の内側LOPO（26名で学習、1名で評価）で特徴を選ぶ。外側対象者のラベルは特徴選択・補正・尺度変換に使わない。全体の候補自体には過去の探索知識が含まれる。',
'- 8候補から1～3特徴の全92組合せと8特徴全部の計93構成。音声単独とテキスト統合の186条件＋テキスト単独1条件＝187条件。',
'- 分類器は既存のクラス重み付きL2ロジスティック回帰、C=0.1を固定。今回は分類器・C・集約・VAD閾値は探索していない。したがって結果はこの探索範囲内の到達値であり、全手法の最大精度ではない。',
'- 内側のAccuracyを優先し、同率ならMacro-F1、少ない特徴数、候補順で決定。「音声単独」「必ず音声を使う統合」「テキスト単独も選択可能」を別々に選択。',
'- 最多クラス基準の同数時は低→中→高の固定順で決定。以前のvalue_counts順に依存した質問別最多基準とは同点処理が異なり、以前の基準値と直接同一視しない。',
'- 元の音声特徴は基準音声相対差と学習側の設問中央値で補正。調音速度とフィラー率には対応する基準音声値がないため相対差補正なし。前処理は全分割で学習側のみ。',
'- 調音速度は文字起こしからの推定モーラ数÷VAD活動時間、フィラーは文字起こしからの候補検出率。完全に音声波形だけで算出する特徴ではなく、ASR・文字起こしの欠落や正規化に影響される。内容正誤を入力したわけではない。',
'- 「探索的最高」は固定187条件の外側LOPO結果を全て見て選ぶ。特徴選択込みの性能とは区別し、未知データへの保証には使わない。','']
for target,title in [('participant','被験者単位'),('answer','回答単位')]:
    s=pd.read_csv(OUT/f'{target}_summary.csv');fixed=pd.read_csv(OUT/f'{target}_fixed_conditions.csv');freq=pd.read_csv(OUT/f'{target}_selection_frequency.csv');eff=pd.read_csv(OUT/f'{target}_addition_effects.csv');ci=pd.read_csv(OUT/f'{target}_paired_changes.csv');pred=pd.read_csv(OUT/f'{target}_predictions.csv')
    report+=['## '+title+'の結果','',mdtable(['方法','一致数','Accuracy','Macro-F1','中Recall'],[[METHOD[r.method],f'{r.correct}/{r.n}',f'{r.accuracy:.1%}',f'{r.macro_f1:.3f}',f'{r.middle_recall:.1%}'] for r in s.itertuples()]),'']
    for family in ['audio','fusion']:
        cand=fixed[fixed.model.str.startswith(family+'_')].copy();cand['count']=cand.features.str.split('|').str.len()
        top=cand.sort_values(['accuracy','macro_f1','count','model'],ascending=[False,False,True,True]).head(5)
        report += [f'### 探索上の上位条件：{family}','',mdtable(['音声特徴','一致数','Accuracy','Macro-F1'],[[feature_text(r.features),f'{r.correct}/{r.n}',f'{r.accuracy:.1%}',f'{r.macro_f1:.3f}'] for r in top.itertuples()]),'']
    report+=['### 選択頻度と追加効果','',
        '選択頻度は28回の外側分割において、内側評価で選ばれた回数。追加効果は同じ特徴構成へ当該特徴だけを加えた全固定条件間の差の平均であり、探索的記述。比較間は独立でなく、因果効果や有意差ではない。','']
    ff=freq[freq.family=='fusion'].merge(eff[eff.family=='fusion'],on=['target','family','feature','feature_ja'])
    ff=ff.sort_values(['count','mean_delta'],ascending=False)
    report += [mdtable(['特徴','統合での選択回数','平均追加効果（pt）','改善/悪化の比較数'],[[r.feature_ja,f'{r.count}/28',f'{r.mean_delta*100:+.2f}',f'{r.positive}/{r.negative}（全{r.comparisons}比較）'] for r in ff.itertuples()]),'']
    report += ['### テキスト単独からの変化','',mdtable(['方法','改善','悪化','Accuracy差95%区間（pt）'],[[METHOD[r.method],r.improved,r.worsened,f'[{r.ci_low*100:+.1f}, {r.ci_high*100:+.1f}]'] for r in ci.itertuples() if r.method in ['nested_audio','nested_fusion','nested_text_or_fusion']]),'',
    '区間は被験者単位10,000回の再標本化。28回答・168回答を独立に再標本化していない。再学習はせず保存済みOOF正誤の差を再標本化しており、学習・探索全体の不確実性を完全には表さない。多条件比較の補正なし。','']
    # 収集群別のOOF性能。新8名専用外部評価ではない。
    inp=pd.read_csv(OUT/'input_anonymous.csv');cohort=inp.drop_duplicates('participant_id').set_index('participant_id').cohort
    pred['cohort']=pred.participant_id.map(cohort)
    sub=pred.groupby(['method','cohort']).correct.agg(['count','sum','mean']).reset_index();sub.to_csv(OUT/f'{target}_cohort_results.csv',index=False,encoding='utf-8-sig')
    report += ['### 収集群別の内訳','',mdtable(['方法','旧20名由来','新8名由来'],[[METHOD[name]]+[f"{int(z.iloc[0]['sum'])}/{int(z.iloc[0]['count'])}（{z.iloc[0]['mean']:.1%}）" for c in ['old20','new8'] for z in [sub[(sub.method==name)&(sub.cohort==c)]]] for name in ['text','nested_fusion','nested_text_or_fusion']]),'',
    '全28名LOPOの内訳であり、新8名を評価する際には他の新7名が学習側に含まれる。旧20名だけで学習→新8名という以前の評価とは別条件。','']
    fig,ax=plt.subplots(figsize=(11,5));plot=s[s.method.isin(['text','fixed3_fusion','nested_fusion','nested_text_or_fusion','exploratory_best_fusion'])]
    ax.bar(range(len(plot)),plot.accuracy*100,color=['#426786' if 'exploratory' not in x else '#D38749' for x in plot.method]);ax.set_xticks(range(len(plot)),[METHOD[x].replace('・','\n') for x in plot.method],fontsize=10);ax.set_ylim(0,105);ax.set_ylabel('Accuracy（%）');ax.set_title(title+'：28名を分離した評価')
    for i,r in enumerate(plot.itertuples()):ax.text(i,r.accuracy*100+2,f'{r.accuracy:.1%}\n{r.correct}/{r.n}',ha='center')
    fig.text(.5,.01,'橙：全結果を見て事後選択した探索値。未知性能・精度上限ではない。',ha='center',fontsize=10);fig.tight_layout(rect=[0,.06,1,1])
    fig.savefig(FIG/f'{target}_accuracy.png',dpi=240);fig.savefig(FIG/f'{target}_accuracy.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5));fs=freq[freq.family=='fusion'].sort_values('count')
    ax.barh(fs.feature_ja,fs['count'],color='#158F8A');ax.set_xlim(0,30);ax.set_xlabel('選択回数（外側28分割）');ax.set_title(title+'：内側LOPOで選んだ統合モデルの特徴')
    for i,r in enumerate(fs.itertuples()):ax.text(r.count+.3,i,str(r.count),va='center')
    fig.tight_layout();fig.savefig(FIG/f'{target}_selection_frequency.png',dpi=240);fig.savefig(FIG/f'{target}_selection_frequency.pdf');plt.close(fig)
    if target=='answer':
        alt=inp[['participant_id','question_id','alt_label','review']]
        z=pred.merge(alt,on=['participant_id','question_id'],validate='many_to_one');altrows=[]
        for name,g in z.groupby('method'):
            altrows.append(dict(method=name,n=len(g),primary_correct=int(g.correct.sum()),alternative_correct=int((g.predicted==g.alt_label).sum()),unflagged_n=int((g.review==0).sum()),unflagged_correct=int(g.loc[g.review==0,'correct'].sum())))
        pd.DataFrame(altrows).to_csv(OUT/'answer_label_sensitivity.csv',index=False,encoding='utf-8-sig')
        report+=['### 採点境界への補助点検','',mdtable(['方法','主採点一致','別採点案への一致'],[[METHOD[r['method']],r['primary_correct'],r['alternative_correct']] for r in altrows if r['method'] in ['text','nested_fusion','nested_text_or_fusion']]),'',
        'ここは主採点で学習済みの予測を別採点案へ照合しただけで、別採点案による再学習ではない。別ラベルで学習する検証とは区別する。','']
report+=['## 解釈の注意と成果物','',
'選択頻度が高い特徴はこの候補・モデル・評価において繰り返し選ばれたという意味で、理解度の因果的指標や最適特徴の証明ではない。効果が薄い特徴も他のモデル・測定・データでは有効な可能性がある。','',
'発話割合・連続発話・ポーズ平均は同じ発話時間S、無音時間P、ポーズ数Nから得られる。実装上、連続発話平均=S/(N+1)、発話割合=S/(S+P)、平均ポーズ=P/N（N=0は0）という関係を持つため、重複情報となり得る。','',
'フィラー率と調音速度は文字起こしに依存する。息・フィラー・最初の実質回答の区別が全件で監査済みではなく、発声待ち時間は録音起点の代理値である。F0や音量は声質・収録条件も反映するため、選択された理由を心理状態として断定しない。','',
'実行：`./rakuten-env/bin/python 20261026/lopo28_feature_search/run.py --workers 4`、報告再生成：`./rakuten-env/bin/python 20261026/lopo28_feature_search/report.py`。既存仮想環境のnumpy/pandas/scikit-learn/scipy/matplotlibを使用。','',
'protocol.jsonに事前設定と入力ハッシュ、input_anonymous.csvに入力、*_fixed_conditions.csvに全条件、*_selections.csvに各外側評価の選択、*_predictions.csvに推定、*_addition_effects.csvに追加効果、figures/に画像を保存。cache/に一人・二人除外の予測を保存し再開可能。','']
(OUT/'28名LOPO_検証結果.md').write_text('\n'.join(report),encoding='utf-8')
print(OUT/'28名LOPO_検証結果.md')
