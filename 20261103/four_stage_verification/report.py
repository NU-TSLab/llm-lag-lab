"""Build evidence-linked Japanese reports and deterministic matplotlib figures."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
O=Path(__file__).resolve().parent
SCOPE={'old20_LOPO':'旧20名LOPO','all28_LOPO':'全28名LOPO','old20_to_new8':'旧20名学習→追加8名'}
UNIT={'feature_mean':'6回答の特徴を先に平均','prob_mean':'回答別確率を単純平均','prob_weighted':'回答別確率を加重平均'}
COR={'raw':'補正なし','difference':'単純差','relative':'安定化相対差'}
F={'response_onset_latency_seconds':'発声待ち時間','continuous_speech_mean_seconds':'平均連続発話時間','internal_speech_ratio':'内部発話割合'}
def read(n):return pd.read_csv(O/(n+'.csv'))
def write(n,lines):(O/n).write_text('\n'.join(lines)+'\n',encoding='utf-8')
def score(row):return f'{row.accuracy:.1%}（{int(row.correct)}/{int(row.n)}）'
def metrics_table(m,conditions,labels=None):
    lines=['|条件|旧20名LOPO|全28名LOPO|旧20名→追加8名|','|---|---:|---:|---:|']
    for c in conditions:
        z=m[m.condition==c].set_index('scope');lines.append('|'+(labels or {}).get(c,c)+'|'+'|'.join(score(z.loc[s]) for s in SCOPE)+'|')
    return lines
def paired_table(z):
    lines=['|評価|比較|改善人数|悪化人数|精度差|探索的95%区間|正確McNemar p|','|---|---|---:|---:|---:|---|---:|']
    for r in z.itertuples():lines.append(f'|{SCOPE[r.scope]}|{r.reference} → {r.alternative}|{r.improved}|{r.worsened}|{r.accuracy_delta*100:+.1f}pt|{r.ci_low*100:+.1f}～{r.ci_high*100:+.1f}pt|{r.mcnemar_exact_p:.3f}|')
    return lines
LIMIT=['', '## 解釈上の共通制約','',
 '28名は過去に探索で確認済み。音声検出の「最高設定」や特徴候補にも過去の結果が影響するため、今回のNested LOPOでも完全な未見データ評価には戻らない。追加8名は低5名・中3名・高0名。高クラスの適用性能を確認するデータではない。',
 '信頼区間は保存済みの被験者単位の予測正誤を対応付きで1万回再標本化した百分位区間であり、全学習・条件選択を再実行した区間ではない。正確McNemar検定もLOPOの重複学習による依存や過去の探索を除去せず、補助的な探索統計である。p値や最高値だけで有効性を断定しない。',
 '原因分析は関連と予測変化の検証であり、心理的な想起・説明構成の原因を音声だけから確定するものではない。',
 '参考3特徴の発声待ち時間はカット済み録音の開始から最初の活動検出までであり、質問終了からの厳密な回答開始潜時ではない。息・雑音・フィラーの自動検出妥当性を今回新たに聴取確認したわけではない。',
 '元音声・既存コード・既存採点・過去結果は変更していない。外部APIや外部サーバーへの音声送信は行っていない。個人名は用いずP番号で出力。']
def stage1():
    m=read('01_metrics');c=read('01_correlations');st=read('01_segment_stability');sg=read('01_equal10s_baseline_segments');pairs=read('01_paired_comparisons')
    conditions=['full_raw','full_difference','full_relative','first10_relative','middle10_relative','last10_relative']
    names=dict(zip(conditions,['基準音声補正なし','基準全体：単純差','基準全体：安定化相対差','基準先頭10秒：相対差','基準中央10秒：相対差','基準末尾10秒：相対差']))
    lines=['# ① 基準音声補正の原因分析','', '## 何をしたか・なぜ行ったか','',
      '同じ回答から得た平均連続発話時間1特徴と同じ分類器を固定し、基準音声の補正方式・使用区間だけを変えた。補正が個人差以外の有用な情報まで消していないか確認するためである。',
      '補正なし x、単純差 x−b、安定化相対差 (x−b)/(|b|+e) の3方式を比較。e=max(その回の学習者の基準値絶対値中央値×0.1,0.001)。欠損値の中央値補完→RobustScaler→balanced L2多クラスロジスティック回帰、C=0.1、max_iter=3000、seed42。6回答の特徴を算術平均して被験者1行で学習。質問別中央値補正は使用しない。',
      '基準音声を16kHzモノラルで読込み、先頭・中央・末尾の等長10秒を再抽出。音量RMS（窓512点=32ms、ホップ160点=10ms）と既存の同じエネルギー活動検出処理を再利用。録音形式・窓長をそろえて比較するためであり、16kHzや10秒を最適値と証明したわけではない。切り出しごとに音量閾値を再計算するため、内容差と閾値再推定の影響は分離できない。',
      '検出設定はalpha=.425、cap=25dB、shift=+1dB、最小活動長=.08秒、短い間の結合=.20秒。閾値=max(p10+.425×(p90−p10),ピーク−25)+1dB。固定の絶対dB SPL閾値ではない。',
      f'基準音声28件はすべて10秒以上あり、{len(sg)}区間すべてで活動区間を抽出できた。30秒未満の録音では3区間が重なるため、独立した再測定や別セッションでの信頼性を示すものではない。開始待ち時間は切り出しで起点が変わるため、この区間変更の予測比較には使用しない。',
      '相関は旧20名・追加8名・全28名別に、回答値、基準値、単純差、相対差と得点のSpearman順位相関を計算。さらに回答値と基準値の相関、1名除外時の相関範囲、全45検定のBenjamini–Hochberg補正q値を記録。相対差の記述統計は群内全員の中央値で安定化し、予測時の学習側限定定数とは区別した。',
      '相関用得点は20261028/cohort_audit/participant_features.csvのtest_score、学習用ラベルとテキストは20261028/extended_vad_search/input_snapshot.csvの固定値を再利用。今回採点表の再採点や得点記録の変更はしていない。',
      '', '## 推定結果','']+metrics_table(m,conditions,names)+['','## 平均連続発話時間と得点の関係','', '|群|回答値|基準値|単純差|相対差|','|---|---:|---:|---:|']
    for group in ['old20','new8','all28']:
        z=c[(c.cohort==group)&(c.feature=='continuous_speech_mean_seconds')].set_index('form');lines.append('|'+group+'|'+'|'.join(f'{z.loc[k,"rho"]:.3f}' for k in ['answer','baseline','difference','relative'])+'|')
    run=st[st.feature=='continuous_speech_mean_seconds']
    lines+=['',f'10秒区間間の平均連続発話時間の最大−最小は、被験者中央値で{run.segment_range.median():.3f}秒、最大{run.segment_range.max():.3f}秒だった。区間による値の変動と、その変動による推定変化を確認した。',
      '', '## 何が言えるか','',
      '補正方式・基準区間を変えると分類が大きく変わる。追加8名では、全体基準による単純差・相対差とも補正なしを下回った。したがって、相対差の分母だけが問題とは限らず、基準値を差し引くこと自体も検討対象である。',
      '区間の変更で予測が変わることは確認したが、末尾が最も正しい通常発話だと聴取確認したわけではない。追加8名で良かった区間を採用理由にしない。単純に補正不要とも一般化しない。',
      '追加8名の基準音声自体と得点の順位相関は0.498、回答と基準の順位相関は0.643であった。単純差でも相対差でも得点相関が0.038へ下がったため、分母の安定化定数だけが主因という説明では不十分である。ただしn=8の関連であり、基準音声が理解度を直接含むと証明したものではない。',
      '', '## 改善・悪化の対応比較','']+paired_table(pairs[pairs.alternative.isin(['full_difference','full_relative'])])+['',
      '個人別の判定変化は01_participant_changes.csv、各区間の時刻・特徴は01_equal10s_baseline_segments.csv。相関の計算式に回答と基準が共通に現れる数学的な結合もあるため、相関変化だけから補正の因果的な悪影響は証明しない。']+LIMIT
    write('①_基準音声補正_報告.md',lines)
    return m,names
def stage2():
    ranks=read('02_all_candidate_ranks');ch=read('02_choices');m=read('02_metrics')
    lines=['# ② 条件選択の不安定さ','', '## 何をしたか','',
      '前回と同じ24候補（VAD2×学習単位2×補正有無2×C3）を用い、各候補の内側LOPOの成績をすべて保存した。最良値だけでは、特定の1名や同点処理による選択を見落とすためである。',
      'Cは0.1,0.03,0.3。先に被験者平均／回答学習後の確率加重平均、補正なし／相対差、従来／最高VADを比較。候補順はprotocolと02_all_candidate_ranks.csvに記録。正解人数が最大、同点ならMacro-F1、それも同点なら候補順で選択。',
      '旧20名・全28名で全員を使った選択を求めた後、1名ずつ除外し、残りの人だけでLOPOによる条件選択をやり直した。その選択に全く参加していない除外者を推定した（Nested LOPO）。旧20名で条件を選び、20名全員で再学習して追加8名を推定する比較も行った。','',
      '## 選択の安定性','', '|群|全員時と同じ条件を選んだ回数|正解人数の最良・次点が同数の回数|選択された異なる条件数|','|---|---:|---:|---:|']
    for group in ['old20','all28']:
        z=ch[(ch.group==group)&(ch.heldout!='none_full_selection')];lines.append(f'|{group}|{int(z.same_as_full.sum())}/{len(z)}|{int((z.gap_correct==0).sum())}/{len(z)}|{z.config.nunique()}|')
    lines+=['','## 最良候補と次点の差','',
      '正解人数が同数でもMacro-F1の差で選ばれる場合がある。「同数＝全く同じ性能」とはしないが、Accuracyで明確に勝った条件とも説明しない。全順位は02_all_candidate_ranks.csv、被験者除外ごとの候補は02_choices.csv。',
      '', '|評価|正解数|Accuracy|Macro-F1|','|---|---:|---:|---:|']
    for r in m.itertuples():lines.append(f'|{r.condition}|{r.correct}/{r.n}|{r.accuracy:.1%}|{r.macro_f1:.3f}|')
    lines+=['','## 解釈','',
      '被験者の除外による条件変更や、同点候補の多さを確認できる。ただし1名を除くと標本数・クラス重み・前処理統計も変わるため、その人物が原因で悪化したとは断定しない。',
      'この分析は既存の24候補の順位を点検するものであり、他のすべての設定より最適な候補を証明するものではない。候補拡大や別の選択基準を追加する場合は、同じデータ上の探索として扱う。']+LIMIT
    write('②_条件選択安定性_報告.md',lines)
    return ch
def stage3():
    m=read('03_metrics');om=read('03_leave_one_answer_out');rel=read('03_confidence_reliability')
    lines=['# ③ 6回答の集約方法の比較','', '## 何をしたか・固定した条件','',
      '平均連続発話時間1特徴、L2ロジスティック回帰C=.1、balanced、中央値補完、RobustScalerを固定。VAD2×基準音声補正3×集約方法3=18条件を同じ被験者分割で比較した。主比較は最高VAD内で集約方法だけを変更する比較であり、従来VADは感度分析として分けた。質問別補正なし。',
      '特徴先行平均：6回答の特徴を算術平均し1人1行で学習。確率単純平均：回答単位で学習し、6回答の予測確率を等重みで平均。確率加重平均：同じ回答単位モデルの確率を、最大確率−第2確率（下限.05）で重み付け。単純平均と加重平均は同一モデルの出力をまとめる処理だけが異なる。',
      '特徴先行平均と確率集約は学習単位・学習行数も異なるため、差を平均化の順番のみの効果とはみなさない。',
      '1回答除外分析は、学習済みモデルを固定して推論時に1問ずつ除外した（学習側から当該設問を除いて再学習した分析ではない）。最終クラスの反転と確率ベクトルのL1差を保存し、1問依存を調べた。',
      '確率の最大値を0–.4、.4–.6、.6–.8、.8–1.0の固定区間に分け、被験者ラベルとの回答別一致率を集計した。回答内容の正誤との一致や正式な校正性能ではない。回答は被験者内で依存し、少数区間もあるため記述的診断とした。',
      '', '## 最高VADでの比較','']
    cs=['winner_'+cor+'_'+u for cor in COR for u in UNIT]
    names={c:COR[cor]+'／'+UNIT[u] for cor in COR for u in UNIT for c in ['winner_'+cor+'_'+u]}
    lines+=metrics_table(m,cs,names)+['','## 1回答除外時の反転','', '|条件|旧20名→追加8名：反転した人|全28名LOPO：反転した人|','|---|---:|---:|']
    for name in om.condition.unique():
        parts=[]
        for scope in ['old20_to_new8','all28_LOPO']:
            z=om[(om.condition==name)&(om.scope==scope)].groupby('participant_id').flip.any();parts.append(f'{int(z.sum())}/{len(z)}')
        lines.append('|'+name+'|'+'|'.join(parts)+'|')
    lines+=['','## 解釈','',
      '先行平均で改善しても、回答単位で理解度を正しく測定できたという意味ではない。最終ラベルが被験者単位なので、回答間ばらつきをまとめる方法が適合している可能性がある。',
      '加重平均で悪化する場合、判定が明確な誤推定が大きい重みを持つ可能性がある。03_answer_probabilities.csvと03_confidence_reliability.csvで追跡できるが、「高確信の誤答が原因」と個々に確定するには出力を照合する。',
      '追加8名で最も良かった集約方法をそのまま未知データ性能の証拠とはしない。④では学習側だけで選ぶ手順も評価した。']+LIMIT
    write('③_回答集約_報告.md',lines)
    return m,om
def stage4():
    m=read('04_metrics');pair=read('04_paired_comparisons');changes=read('04_participant_changes');choices=read('04_choices')
    cs=['text_raw_feature_mean','audio1_raw_feature_mean','fusion1_raw_feature_mean','nested_text','nested_audio1','nested_fusion1','legacy3_text','legacy3_audio3','legacy3_fusion3']
    names=dict(zip(cs,['固定・テキスト2特徴・先行平均','固定・音声1特徴・補正なし・先行平均','固定・テキスト＋音声1特徴・先行平均','学習側選択・テキスト','学習側選択・音声1特徴','学習側選択・テキスト＋音声1特徴','参考：従来テキスト','参考：従来音声3特徴','参考：従来テキスト＋音声3特徴']))
    lines=['# ④ テキストへの音声追加効果','', '## 何をしたか','',
      '主比較は既存の文章難易度・専門語彙難易度の2特徴、平均連続発話時間の1特徴、その3特徴の連結を同じL2ロジスティック回帰に入力する比較。文字起こしを再生成したり専門語彙DBへ問い合わせたりせず、再現用スナップショットの固定テキスト2特徴を再利用。音声の意味内容を追加抽出していない。',
      '基準音声補正3方式と集約3方式を学習側で比較。C=.1は固定し、主比較の質問中央値補正は全条件でなし。テキストは補正不要なので集約3候補、音声・統合はそれぞれ3×3=9候補。全モダリティで使える集約メニューと分類器をそろえたが、入力に必要な処理が違うため候補数は同一ではない。',
      '①～③の追加8名の良否で候補を削らず、指定したメニューを保持して評価対象者を外した内側LOPOで選択。正解人数→Macro-F1→候補順の同点処理を固定し、旧20名LOPO・全28名LOPO・旧20名で選択して追加8名推定を実施。特徴数の選択やVAD再探索は行っていない。',
      '参考比較は従来の3音声特徴（発声待ち時間・平均連続発話時間・内部発話割合）、基準相対差・質問別中央値補正・確率加重平均を固定。これは主比較の1特徴モデルと処理が複数異なるため別枠とした。',
      '', '## 結果','']+metrics_table(m,cs,names)+['','## 音声追加による改善・悪化','']
    sub=pair[(pair.reference=='nested_text')&(pair.alternative=='nested_fusion1')]
    lines+=paired_table(sub)+['',
      '対応比較の全36検定についてBH補正q値を04_paired_comparisons.csvに保存。検定対象は3クラスそのものではなく、同じ人の「正解／不正解」の対応表。正確McNemar検定は改善人数と悪化人数を比べる。p値が大きくても効果がないと確定せず、小標本の限界と精度差の区間を併記する。',
      '', '## 改善・悪化した追加8名（学習側選択）','', '|ID|正解|テキスト|統合|変化|','|---|---|---|---|---|']
    z=changes[(changes.reference=='nested_text')&(changes.alternative=='nested_fusion1')&(changes.scope=='old20_to_new8')]
    for r in z.itertuples():lines.append(f'|{r.participant_id}|{r.truth}|{r.before}|{r.after}|'+('改善' if r.change>0 else '悪化' if r.change<0 else '正誤変化なし')+'|')
    lines+=['','## 結論の範囲','',
      '条件固定の性能と、学習側だけで条件を選ぶ手順の性能を分ける。今回の主比較は「音声1特徴を加えた場合」であり、音声情報全般の有効・無効を結論する実験ではない。',
      '学習側選択の同じ人に対する差を重視し、一部の固定候補の最高精度だけで音声が有効としない。改善した人と悪化した人はCSVで追跡し、原因の推測と観測事実を分ける。']+LIMIT
    lines[-len(LIMIT):-len(LIMIT)]=['',
      '重要：追加8名のテキストは、特徴先行平均4/8、回答別確率の単純平均5/8、加重平均6/8だった。旧20名内では先行平均が選ばれたため、学習側選択テキストの評価は4/8となった。今回の統合5/8はこの選択手順のテキスト4/8より1名多いが、従来固定のテキスト加重平均6/8を上回らない。分母の違う比較や、テキスト側の悪化を隠して改善と主張しない。',
      '追加8名の学習側選択では、音声追加でP025が高→中となり正解した。P017は高→中に変化したが正解は低のままで未解決。改善1名・悪化0名はこの選択手順内の比較であり、全員への有効性を示すものではない。',
      '参考として、学習側の最多クラスを常に予測する単純モデルも評価した。追加8名では同数時の固定順（低→中→高）により低を予測し5/8、全28名LOPOでは12/28だった。今回の追加8名における統合5/8は、この単純基準も上回っていない。旧20名LOPOでは低・高同数の構成と1名除外で最多クラスが入れ替わり0/20となるため、この0%を一般的な偶然精度とは扱わない。詳細は05_majority_baseline_metrics.csv。']
    write('④_音声追加効果_報告.md',lines)
    return m,names
def figures(m1,names1,ch,m3,om,m4):
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';fontManager.addfont(font);plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':10,'pdf.fonttype':42})
    colors=['#326ca8','#d68635','#3a956c'];figdir=O/'figures';figdir.mkdir(exist_ok=True)
    def finish(fig,name):
        fig.tight_layout(rect=[0,.06,1,.94])
        for ext in ['png','pdf']:fig.savefig(figdir/(name+'.'+ext),dpi=250,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5));cs=list(names1);xx=np.arange(len(cs))
    for k,scope in enumerate(SCOPE):
        z=m1[m1.scope==scope].set_index('condition').loc[cs];bars=ax.bar(xx+(k-1)*.24,z.accuracy*100,.24,label=SCOPE[scope],color=colors[k]);ax.bar_label(bars,labels=[f'{r.correct}/{r.n}' for r in z.itertuples()],fontsize=8,padding=2)
    ax.set_xticks(xx,['補正なし','全体\n単純差','全体\n相対差','先頭10秒\n相対差','中央10秒\n相対差','末尾10秒\n相対差']);ax.set_ylim(0,105);ax.set_ylabel('被験者単位Accuracy（%）');ax.legend(loc='upper left',ncol=3,fontsize=9);fig.suptitle('基準音声の補正方式・使用区間による推定の変化（音声1特徴）');fig.text(.5,.01,'旧20名・全28名は被験者LOPO。追加8名は旧20名のみで学習。探索的比較・高理解度者なし。',ha='center',fontsize=9);finish(fig,'図1_基準音声補正の影響')
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for ax,group in zip(axs,['old20','all28']):
        z=ch[(ch.group==group)&(ch.heldout!='none_full_selection')];counts=z.groupby('config').size().sort_values(ascending=False)
        labels=[]
        for config in counts.index:
            vad,mode,unit,cor,C,q=json.loads(config);labels.append(f'{"旧" if vad=="base" else "候補"}VAD／'+('先行平均' if unit=='feature_mean' else '加重平均')+f'／{COR[cor]}／C={C}')
        ax.barh(np.arange(len(counts)),counts.values,color=colors[0]);ax.set_yticks(np.arange(len(counts)),labels,fontsize=8);ax.invert_yaxis();ax.set_xlabel('選択回数');ax.set_title(f'{group}：評価対象者を外した条件選択')
    fig.suptitle('どの被験者を外すかで選択条件が変わるか');fig.text(.5,.01,'24候補から内側LOPOで選択。過去の探索の影響は残る。候補VADは過去の最高設定。',ha='center',fontsize=9);finish(fig,'図2_条件選択の頻度')
    fig,axs=plt.subplots(1,3,figsize=(12,4.6))
    for ax,scope in zip(axs,SCOPE):
        for k,unit in enumerate(UNIT):
            vals=[m3[(m3.scope==scope)&(m3.condition=='winner_'+cor+'_'+unit)].accuracy.iloc[0]*100 for cor in COR]
            bars=ax.bar(np.arange(3)+(k-1)*.24,vals,.24,label=UNIT[unit],color=colors[k]);ax.bar_label(bars,fmt='%.0f',fontsize=8,padding=2)
        ax.set_xticks(range(3),list(COR.values()),fontsize=9);ax.set_ylim(0,105);ax.set_title(SCOPE[scope]);ax.set_ylabel('Accuracy（%）')
    axs[0].legend(fontsize=7,loc='upper left');fig.suptitle('6回答のまとめ方の比較（平均連続発話時間1特徴）');fig.text(.5,.01,'同じC=.1・音声検出設定。先行平均と確率集約では学習単位も異なる。探索的比較。',ha='center',fontsize=9);finish(fig,'図3_回答集約方法の比較')
    fig,axs=plt.subplots(1,2,figsize=(10,4.7))
    for ax,scope in zip(axs,['old20_to_new8','all28_LOPO']):
        for k,kind in enumerate(['fixed','nested']):
            names=['text_raw_feature_mean','audio1_raw_feature_mean','fusion1_raw_feature_mean'] if kind=='fixed' else ['nested_text','nested_audio1','nested_fusion1']
            z=m4[m4.scope==scope].set_index('condition').loc[names];bars=ax.bar(np.arange(3)+(k-.5)*.32,z.accuracy*100,.32,label='固定候補・先行平均' if k==0 else '学習側だけで条件選択',color=colors[k]);ax.bar_label(bars,labels=[f'{r.correct}/{r.n}' for r in z.itertuples()],fontsize=9,padding=2)
        ax.axhline(62.5 if scope=='old20_to_new8' else 100*12/28,color='#777',linestyle=':',label='学習側最多クラス基準')
        ax.set_xticks(range(3),['テキスト','音声1特徴','テキスト＋音声']);ax.set_ylim(0,105);ax.set_ylabel('Accuracy（%）');ax.set_title(SCOPE[scope]);ax.legend(fontsize=8)
    fig.suptitle('音声追加の効果：固定候補と条件選択手順を区別');fig.text(.5,.01,'音声は平均連続発話時間。固定候補は補正なし。全データ探索済みで独立確認ではない。',ha='center',fontsize=9);finish(fig,'図4_音声追加効果の再評価')
def summary(m1,ch,m3,om,m4):
    z=ch[ch.heldout!='none_full_selection'];pairs=read('04_paired_comparisons');lines=['# 4段階検証：何を行い、何が分かったか','',
      '## 対象・共通条件','',
      '旧20名120回答と追加8名48回答、基準音声28件を使用。主対象は平均連続発話時間1特徴。テキストは既存の文章難易度・専門語彙難易度。正解は従来の被験者得点由来3クラスを固定。音声・既存コード・採点は上書きせず、ローカル処理のみ。',
      '分類器はL2正則化付き多クラスロジスティック回帰（balanced）。欠損値補完とRobustScalerは学習側だけでfit。同一人物の6回答は同じ側に置く。3特徴統合の旧82.1%条件は参考として再現し、1特徴主比較と混ぜない。',
      '', '## ① 基準音声補正','',
      '補正なし／単純差／安定化相対差、および基準音声の等長10秒区間3か所を比較。Spearman相関と1名除外分析で補正前後を点検した。',
      '追加8名では補正なし7/8名に対し、全体基準の差分・相対差はいずれも3/8名。等長区間の相対差は先頭1/8・中央1/8・末尾5/8。区間による依存性を確認したが、どの区間が真の通常発話かを自動確定したわけではない。',
      '', '## ② 条件選択の不安定さ','']
    for group in ['old20','all28']:
        d=z[z.group==group];lines.append(f'- {group}：全員で選んだ条件と一致したのは{int(d.same_as_full.sum())}/{len(d)}回。最良・次点の正解人数が同数なのは{int((d.gap_correct==0).sum())}/{len(d)}回。選ばれた条件は{d.config.nunique()}種類。')
    lines+=['','候補の正解人数が同点の場合、Macro-F1や候補順が最終選択に関わる。単一の最高候補を「明確に最適」と扱わない。条件選択の中に評価対象者を入れないNested LOPOも実施した。','',
      '## ③ 6回答の集約','']
    cs=['winner_raw_feature_mean','winner_raw_prob_mean','winner_raw_prob_weighted']
    lines+=metrics_table(m3,cs,dict(zip(cs,UNIT.values())))
    lines+=['','学習済みモデルを固定して1回答ずつ外す推論感度分析も行い、反転した人を記録した。先行平均は学習単位も変えるため、改善を平均化だけの因果効果とはしない。','',
      '## ④ テキストへの音声追加','']
    lines+=metrics_table(m4,['nested_text','nested_audio1','nested_fusion1'],{'nested_text':'学習側選択：テキスト','nested_audio1':'学習側選択：音声1特徴','nested_fusion1':'学習側選択：テキスト＋音声1特徴'})
    lines+=['']+paired_table(pairs[(pairs.reference=='nested_text')&(pairs.alternative=='nested_fusion1')])+['',
      '追加8名ではP025（中）が高→中に改善し、正誤の悪化は0名。ただし今回の条件選択テキストは4/8であり、従来の固定したテキスト加重平均6/8より低い。統合5/8は条件選択テキスト4/8を上回ったが、固定テキスト6/8を上回る改善は確認できない。',
      '学習側の最多クラスを予測する単純基準は追加8名5/8、全28名12/28。統合の追加8名5/8はこの基準も上回らない。追加8名が低5・中3に偏ることを踏まえ、62.5%という数字だけで有効性を主張しない。',
      '## 今回の位置付け・次にすること','',
      '今回の観測事実は、基準音声・条件選択・回答集約によって予測が変わること、および同じ手順でテキスト単独と比較した改善・悪化人数である。最高値の更新ではなく、どこで不安定になるかを切り分けた結果として扱う。',
      '今後は、精度だけで基準音声区間を選ばず、基準発話の内容・十分な発話量・区間安定性を確認する。条件選択は小標本の同点が多いことを踏まえ、候補を減らす仕様を別の探索として検討する。最終仕様を一つに固定し、新規参加者で同時にテキスト単独と統合を評価する。',
      '', '## 成果物・実行方法','',
      '- ①_基準音声補正_報告.md / ②_条件選択安定性_報告.md / ③_回答集約_報告.md / ④_音声追加効果_報告.md',
      '- 01～04のCSV：特徴、全候補順位、選択条件、個別予測、改善・悪化、検定・信頼区間。figures/：図4種PNG/PDF。',
      '- 実行順：`./rakuten-env/bin/python 20261103/four_stage_verification/run.py --stage all` → `./rakuten-env/bin/python 20261103/four_stage_verification/validate.py` → `./rakuten-env/bin/python 20261103/four_stage_verification/report.py`。段階別は `--stage 1`～`4`。',
      '- 必要ライブラリ：既存rakuten-envのnumpy,pandas,scipy,scikit-learn,librosa,joblib,matplotlib。追加インストールなし。',
      '- 既存変更箇所：なし。新規スクリプト3本と本フォルダ内の出力だけを作成。',
      '- 元音声196件のSHA-256を既存マニフェストと照合し全件一致。前回7/8の1特徴条件、旧・全体Nested LOPO、従来統合23/28・4/8を再現確認。validation.jsonに記録。']+LIMIT
    write('総括_実施内容と結果.md',lines)
def main():
    m1,n1=stage1();ch=stage2();m3,om=stage3();m4,n4=stage4();figures(m1,n1,ch,m3,om,m4);summary(m1,ch,m3,om,m4)
    print((O/'総括_実施内容と結果.md').read_text())
if __name__=='__main__':main()
