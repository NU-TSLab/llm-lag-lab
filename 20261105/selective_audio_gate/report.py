from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
O=Path(__file__).resolve().parent
S={'old20_LOPO':'旧20名LOPO','all28_LOPO':'全28名LOPO','old20_to_new8':'旧20名で選択・学習→追加8名'}
N={'text':'テキストのみ','audio':'音声のみ','early_fusion_reference':'参考：特徴量統合（従来）','late_equal_raw':'常時確率融合：50:50・校正なし','late_equal_calibrated':'常時確率融合：50:50・校正あり','late_selected':'常時確率融合：比率を学習側選択','selective_participant':'被験者単位の切替：学習側選択','selective_answer':'回答単位の切替：学習側選択','family_margin_low':'判定差が小さい時のみ','family_disagree':'両モデル不一致の時のみ','family_margin_low_disagree':'判定差が小さく、かつ不一致','family_margin_low_diverse':'判定差小＋6回答がばらつく','family_margin_low_disagree_diverse':'判定差小＋不一致＋6回答がばらつく'}
RULE={'never':'音声を使わない','disagree':'テキストと音声が不一致','margin_low':'テキストの判定差が閾値未満','margin_low_disagree':'不一致かつテキスト判定差が閾値未満','margin_low_diverse':'テキスト判定差が閾値未満かつ6回答の判定が混在','margin_low_disagree_diverse':'不一致かつ判定差が閾値未満かつ6回答の判定が混在'}
def read(n):return pd.read_csv(O/(n+'.csv'))
def table(m,methods):
    out=['|方法|旧20名LOPO|全28名LOPO|旧20名→追加8名|','|---|---:|---:|---:|']
    for method in methods:
        z=m[m.method==method].set_index('scope');out.append('|'+N[method]+'|'+'|'.join(f'{z.loc[s,"accuracy"]:.1%}（{int(z.loc[s,"correct"])}/{int(z.loc[s,"n"])}）' for s in S)+'|')
    return out
def reason(row):
    if row.audio_used:return '音声使用：'+RULE[row.rule]
    if row.rule=='never':return '学習側で音声なしを選択'
    failed=[]
    if 'disagree' in row.rule and not row.text_audio_disagree:failed.append('両モデルの判定が一致')
    if 'margin_low' in row.rule and not row.text_margin<row.threshold:failed.append('判定差が閾値以上')
    if 'diverse' in row.rule and row.answer_diversity<1/3-1e-12:failed.append('回答間のばらつき条件を満たさない')
    return 'テキストのみ：'+'・'.join(failed)
def main():
    m=read('participant_metrics');d=read('participant_decisions');changes=read('participant_changes');choices=read('selected_rules');ams=read('answer_metrics');pair=read('paired_comparisons')
    # All 36 prespecified contrasts are exploratory; no significance claim based on a subset.
    pp=pair.mcnemar_p.to_numpy();ix=np.argsort(pp);q=np.empty(len(pp));q[ix]=np.minimum.accumulate((pp[ix]*len(pp)/np.arange(1,len(pp)+1))[::-1])[::-1].clip(0,1);pair['bh_q_all_comparisons']=q
    pair.to_csv(O/'paired_comparisons_with_bh.csv',index=False,encoding='utf-8-sig')
    d['decision_reason']=[reason(r) for r in d.itertuples()];d.to_csv(O/'participant_decisions_explained.csv',index=False,encoding='utf-8-sig')
    lines=['# テキストのみ／音声補助の切替検証','', '## 結論','',
      '現在のデータで切替方式を実行した。被験者単位の主切替は、全28名LOPOでテキスト14/28→21/28へ改善したが、常時50:50の確率融合22/28や従来の特徴量統合23/28を上回らなかった。旧20名だけで切替基準を決めて追加8名へ適用すると、テキスト6/8に対し主切替3/8へ悪化した。したがって「補正不要な例を除けばより高精度になる」という仮説は、今回の候補では支持できなかった。',
      '', '## 1. 統合方法の確認','',
      '直近の82.1%などは、文章難易度・専門語彙難易度と補正済み音声3特徴を同じロジスティック回帰へ入れる特徴量統合。別々の推定を割合で混ぜた精度ではない。過去に確率融合も検証したが、両者を区別する。今回はユーザーの提案に合わせ、別々のテキスト分類器・音声分類器の3クラス予測確率を混ぜる処理を新たに評価した。低/中/高のラベル番号やテスト得点を平均したものではない。',
      '', '## 2. 固定した入力・モデル','',
      '旧20名120回答、追加8名48回答、全28名168回答。正解は従来の被験者得点由来の低・中・高。テキスト2特徴=文章難易度と専門語彙難易度、音声3特徴=発声待ち時間・平均連続発話時間・内部発話割合。音声は同じ被験者の基準相対差へ変換後、学習側の質問別中央値を差し引く。',
      '音声検出は過去候補alpha=.425、cap25dB、shift+1dB、短い間の結合.20秒、最小活動長.08秒に固定。中央値補完→RobustScaler→L2多クラスロジスティック回帰C=.1、balanced、max_iter3000、seed42。特徴・VAD・Cの新規探索はしていない。前処理は各学習側のみでfitする。',
      '', '## 3. 評価対象者を使わない条件選択','',
      '主評価は、同じ人の全6回答を外す被験者LOPO。直近の混合回答分割とは異なる。全28名なら評価1名を完全に外し、残り27名内で26名学習・1名評価を回してテキスト/音声の予測を得る。その内側予測だけで確率校正・閾値・混合比率・切替方式を選ぶ。最後に27名全員でモデルを再学習して外側1名へ適用する。旧20名LOPOも同様。追加8名への適用条件は旧20名内LOPOだけで決め、8名の結果を選択に使っていない。',
      'ただし全28名は過去に探索済みで、VAD設定や特徴の選定にもその結果が影響する。この手順で過去の探索バイアスが消えるわけではなく、未見の独立確認ではない。',
      '', '## 4. どのとき音声を使ったか','',
      '被験者単位の主切替では、まず各分類器について6回答の予測確率を、上位2クラス差（下限.05）で加重平均し、被験者のテキスト確率P_Tと音声確率P_Aを作る。これらを別々に温度校正する。校正はsoftmax(log(P)/T)、T候補1,.5,.75,1.5,2から、内側の被験者単位の対数損失が最小となるものを選ぶ。正のTなので単体の予測ラベルは変わらない。',
      '切替候補は①音声なし、②判定差が小さい、③テキストと音声が不一致、④小判定差かつ不一致、⑤小判定差かつ6回答が混在、⑥小判定差かつ不一致かつ混在。判定差は校正後テキストの最大確率−第2確率。小判定差の閾値は内側の判定差の25/50/75パーセンタイルのいずれか。混在は6回答中、最多予測クラスと異なる回答が2つ以上（不一致率>=1/3）。',
      '音声使用時は P_final=(1−w)P_T+w P_A、w=.25,.5,.75を候補とする。不要時はP_final=P_Tとし、元のテキスト判定を維持する。候補39＋音声なし1=40通り。内側Accuracy→Macro-F1→音声使用件数が少ない→音声比率が小さい→列挙順で選択。正解ラベルを推論時の切替条件には使わない。',
      '「音声を使わない」は最終確率へ混ぜない意味。不一致の判定には音声側の推論結果が必要なので、音声処理自体を省略したわけではない。',
      '各回で選ばれる基準が異なるため、全対象者へ一つの任意閾値を後付けしてはいない。単一の最終仕様を検証する追加8名評価では、旧20名で選んだ基準を8名全員に固定適用した。',
      '', '## 5. 被験者単位の結果','']
    lines+=table(m,['text','audio','late_equal_raw','late_equal_calibrated','late_selected','selective_participant','selective_answer','early_fusion_reference'])
    lines+=['','回答単位切替は補足。回答ごとの生のテキスト/音声確率で同じ40候補を比較し、切替後の6確率を加重平均した被験者単位Accuracyで内側選択した。主切替とは違い、温度校正は使わない。音声を使わない回答は元のテキスト確率のまま。',
      '', '## 6. 切替方式ごとの補足比較','',
      '主切替は候補から選ぶ「手順」の評価。どの条件がどう働くかを見えるように、事前に定義した各ルール群内でも、閾値・比率（または音声なし）を内側で選んで評価した。追加8名の結果でルール群を採用・不採用にしたものではない。','']
    lines+=table(m,['family_margin_low','family_disagree','family_margin_low_disagree','family_margin_low_diverse','family_margin_low_disagree_diverse'])
    lines+=['','## 7. 実際の切替件数と改善・悪化','', '|評価|音声使用|テキストのみ|改善人数|悪化人数|','|---|---:|---:|---:|---:|']
    for scope in S:
        z=d[d.scope==scope];c=pair[(pair.scope==scope)&(pair.method=='selective_participant')].iloc[0];lines.append(f'|{S[scope]}|{int(z.audio_used.sum())}/{len(z)}|{int((~z.audio_used).sum())}/{len(z)}|{c.improved}|{c.worsened}|')
    lines+=['','全28名では、主切替は「不一致」のみが13分割、「小判定差かつ不一致」が15分割で選択され、実際に音声を使った人は12名。残り16名はテキスト判定を維持した。',
      '例：P004では校正後のテキスト判定差0.0178が学習側閾値0.1073より小さく、テキスト高・音声中が不一致だったため音声75%で混合し、中へ改善。P003は両モデルとも高のため音声を使わず、高を維持。',
      '一方P005はテキスト低・音声高で不一致でも、判定差0.2290が閾値0.2094以上だったため音声を使わず、低の誤分類が残った。「確信度が高いテキストは正しい」とは限らず、このような救済漏れで常時融合を下回った。',
      '', '## 8. 追加8名に固定した条件と全判定','',
      '旧20名内では「両モデルが不一致のときだけ音声を使い、テキスト25%＋音声75%」が選ばれた。温度は両モデルT=.5。不一致でないときはテキスト100%。判定差の閾値や回答混在条件は、この最終選択には含まれなかった。この条件の旧20名内側成績は17/20だった。',
      '', '|ID|正解|テキスト|音声|音声使用|比率T:A|最終|','|---|---|---|---|---|---|---|']
    for r in d[d.scope=='old20_to_new8'].itertuples():lines.append(f'|{r.participant_id}|{r.truth}|{r.text_prediction}|{r.audio_prediction}|{"あり" if r.audio_used else "なし"}|{(1-r.audio_weight)*100:.0f}:{r.audio_weight*100:.0f}|{r.final_prediction}|')
    lines+=['',
      'P008/P017/P018は両モデル一致でテキストを維持し正解。P007/P012/P025はテキストでは正解だったが、音声の誤判定を混ぜて悪化。P002/P022はテキスト低・音声高のいずれも正解中を捉えず、不正解のまま。旧20名内の音声85%に対し追加8名の音声は37.5%で、旧群で有効だった音声重視の選択が別群に通用しなかった。',
      '50:50融合は生確率で4/8、温度校正後で3/8。校正も混合比率も学習群に依存するため、確率を校正すれば外部群で改善するという保証はない。',
      '', '## 9. 回答単位切替の補足結果','', '|評価|正解基準|テキスト|回答単位切替|','|---|---|---:|---:|']
    for scope,target in [(s,t) for s in S for t in ['truth','content_label']]:
        z=ams[(ams.scope==scope)&(ams.target==target)].set_index('method');tr=z.loc['text'];ga=z.loc['selective_answer'];lines.append(f'|{S[scope]}|{"被験者ラベルを回答へ付与" if target=="truth" else "回答内容のAI暫定採点"}|{tr.accuracy:.1%}（{tr.correct}/{tr.n}）|{ga.accuracy:.1%}（{ga.correct}/{ga.n}）|')
    lines+=['',
      '回答内容採点は既存の暫定AI採点を照合したもので、この切替は内容ラベルで学習していない。追加8名では内容一致も27/48→16/48へ低下し、被験者単位だけの問題ではなかった。',
      '', '## 10. 考察と次の判断','',
      '今回、テキストのみからの改善は全28名LOPOで確認できたが、切替を加えたことによる常時確率融合からの上積みは確認できない。追加8名ではテキスト単独より悪化し、候補ルール群のいずれもテキスト6/8を上回らなかった。現時点ではこの切替を最終モデルとして採用しない。',
      '低判定差・不一致・回答間ばらつきは正解確率を保証する情報ではない。テキストが自信を持って誤る場合も、音声が自信を持って誤る場合もある。どちらが正しいかをこれらだけで区別できないことが、救済漏れと悪化に表れた。',
      '次に改善を検討するなら、音声が誤る原因である測定誤差・基準補正・集団差の点検、テキスト難易度以外の必須概念/誤概念の評価を優先する。今回の追加8名の失敗を見て閾値を変更した場合は別の探索とし、新規被験者で固定ルールを確認する。',
      '正確McNemarと被験者単位1万回の予測正誤再標本化区間をpaired_comparisons.csvへ保存。全36比較のBH補正をpaired_comparisons_with_bh.csvに記載。過去探索・LOPOの学習重複・モデル再学習を含まない区間のため確証的な有効性の根拠にはしない。',
      '追加8名には高がいない。音声の声/息/雑音の区別は今回新たに人手確認していない。切替OFFは「真に音声が不要」と確認した意味ではなく、学習された条件がOFFだった意味。',
      '', '## 出力と再実行','',
      '- participant_decisions_explained.csv：1人ごとの切替理由、実際の判定差・閾値・比率・前後のラベル。',
      '- selected_rules.csv / inner_candidate_scores.csv：各学習側での全40候補と選択結果。',
      '- participant_metrics.csv / participant_changes.csv：精度と全員の改善・悪化。',
      '- answer_decisions.csv / rule_family_decisions.csv：回答別、各ルール群別の切替内容。',
      '- protocol.json / validation.json：固定した設計・検証。入力ハッシュ不変、従来主要結果再現、音声不使用時のテキスト判定維持を確認。',
      '- 新規ファイルは本フォルダ内のみ。既存モデル・元データ・採点・既存コードを変更せず、外部API送信なし。',
      '- 実行：`./rakuten-env/bin/python 20261105/selective_audio_gate/run.py` → `./rakuten-env/bin/python 20261105/selective_audio_gate/report.py`。既存rakuten-envのnumpy,pandas,scipy,scikit-learn,librosa,joblib,matplotlibを使用。']
    (O/'音声切替_検証報告.md').write_text('\n'.join(lines)+'\n')
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';fontManager.addfont(font);plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':10,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,3,figsize=(12,4.8));methods=['text','late_equal_raw','late_selected','selective_participant','selective_answer'];labels=['テキスト','常時\n50:50','常時\n比率選択','被験者\n切替','回答\n切替']
    for ax,scope in zip(axs,S):
        z=m[m.scope==scope].set_index('method').loc[methods];bars=ax.bar(range(len(methods)),z.accuracy*100,color=['#6e8fb0','#669a81','#a4ac73','#ce8c45','#b16d72']);ax.bar_label(bars,labels=[f'{r.correct}/{r.n}' for r in z.itertuples()],padding=3,fontsize=10);ax.set_xticks(range(len(methods)),labels,fontsize=9);ax.set_ylim(0,105);ax.set_ylabel('被験者単位Accuracy（%）');ax.set_title(S[scope],fontsize=11)
    fig.suptitle('音声を使うか切り替えることで、精度は改善したか');fig.text(.5,.01,'切替条件・比率・校正は各学習側の内側LOPOだけで選択。全28名は過去探索済みで、独立確認ではない。',ha='center',fontsize=9);fig.tight_layout(rect=[0,.06,1,.93])
    for ext in ['png','pdf']:fig.savefig(O/('図1_音声切替の比較.'+ext),dpi=250,bbox_inches='tight')
    plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(10,4.6))
    for ax,method in zip(axs,['text','late_equal_raw','selective_participant']):
        row=m[(m.scope=='all28_LOPO')&(m.method==method)].iloc[0];cm=np.array(json.loads(row.cm));ax.imshow(cm,cmap='Blues',vmin=0,vmax=11)
        for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha='center',va='center',fontsize=21,color='white' if v>6 else '#222')
        ax.set_xticks(range(3),['低','中','高']);ax.set_yticks(range(3),['低','中','高']);ax.set_xlabel('推定');ax.set_ylabel('正解');ax.set_title(N[method]+f'\n{row.accuracy:.1%}（{row.correct}/28）',fontsize=10)
    fig.suptitle('全28名LOPO・被験者単位の混同行列');fig.text(.5,.015,'各対象者の全回答を学習・条件選択から除外。音声切替方式は探索的検証。',ha='center',fontsize=9);fig.tight_layout(rect=[0,.07,1,.93])
    for ext in ['png','pdf']:fig.savefig(O/('図2_28名の混同行列.'+ext),dpi=250,bbox_inches='tight')
    plt.close(fig);print('\n'.join(lines[:39]))
if __name__=='__main__':main()
