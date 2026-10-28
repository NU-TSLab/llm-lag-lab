"""Combine broad and local searches; preserve the broad nested test separately."""
from report import *
def main():
    cols=['shift_db','gap_seconds','min_speech_seconds']; evs=['old20_LOPO','all28_LOPO','old20_to_new8']
    frames=[];preds=[];feats=[]
    for phase,path in [('broad',OUT),('fine',OUT/'refinement')]:
        mm=pd.read_csv(path/'metrics.csv');mm['phase']=phase
        mm['key']=mm[cols].apply(lambda r:'|'.join(format(float(v),'.8g') for v in r),axis=1)
        pp=pd.read_csv(path/'predictions.csv').merge(mm[['setting','key']].drop_duplicates(),on='setting',validate='many_to_one');pp['phase']=phase
        ff=pd.read_csv(path/'features.csv').merge(mm[['setting','key']].drop_duplicates(),on='setting',validate='many_to_one');ff['phase']=phase
        frames.append(mm);preds.append(pp);feats.append(ff)
    met=pd.concat(frames);pred=pd.concat(preds);feat=pd.concat(feats)
    dup=met.groupby(['key','evaluation','mode']).accuracy.agg(['min','max']);assert np.allclose(dup['min'],dup['max'])
    met=met.drop_duplicates(['key','evaluation','mode']);pred=pred.drop_duplicates(['key','evaluation','mode','participant_id']);feat=feat.drop_duplicates(['key','participant_id','question_id'])
    met['distance']=abs(met.shift_db)/2+abs(met.gap_seconds-.15)/.05+abs(met.min_speech_seconds-.1)/.04
    met.to_csv(OUT/'combined_metrics.csv',index=False,encoding='utf-8-sig');pred.to_csv(OUT/'combined_predictions.csv',index=False,encoding='utf-8-sig')
    rank=lambda g:g.sort_values(['correct','macro_f1','distance','key'],ascending=[False,False,True,True])
    best=pd.DataFrame([rank(g).iloc[0] for _,g in met.groupby(['evaluation','mode'])]);best.to_csv(OUT/'combined_best.csv',index=False,encoding='utf-8-sig')
    winner=best[(best.evaluation=='all28_LOPO')&(best['mode']=='fusion')].iloc[0]
    ref=met[(met.shift_db==0)&(met.gap_seconds==.15)&(met.min_speech_seconds==.1)].iloc[0]['key']
    matched=pred[(pred.key==winner.key)&(pred.evaluation=='all28_LOPO')&(pred['mode']=='fusion')].merge(pred[(pred.key==ref)&(pred.evaluation=='all28_LOPO')&(pred['mode']=='fusion')][['participant_id','predicted']],on='participant_id',suffixes=('','_ref'))
    matched['change']=np.select([matched.predicted.eq(matched.truth)&matched.predicted_ref.ne(matched.truth),matched.predicted.ne(matched.truth)&matched.predicted_ref.eq(matched.truth)],['improved','worsened'],default='unchanged')
    matched.to_csv(OUT/'best28_changes.csv',index=False,encoding='utf-8-sig')
    oldsel=best[(best.evaluation=='old20_LOPO')&(best['mode']=='fusion')].iloc[0]
    near=met[(met['mode']=='fusion')&(met.evaluation=='all28_LOPO')&(abs(met.shift_db-winner.shift_db)<=.250001)&(abs(met.gap_seconds-winner.gap_seconds)<=.030001)&(abs(met.min_speech_seconds-winner.min_speech_seconds)<=.020001)]
    near.to_csv(OUT/'fine_neighbor_stability.csv',index=False,encoding='utf-8-sig')
    f0=feat[feat.key==ref];fw=feat[feat.key==winner.key]
    changes=fw.merge(f0[['participant_id','question_id',*F,*['normal_'+f for f in F]]],on=['participant_id','question_id'],suffixes=('','_ref'))
    for f in [*F,*['normal_'+f for f in F]]:changes[f+'_change']=changes[f]-changes[f+'_ref']
    changes[['participant_id','question_id','cohort',*[f+'_change' for f in [*F,*['normal_'+f for f in F]]]]].to_csv(OUT/'best28_feature_changes.csv',index=False,encoding='utf-8-sig')
    nm=pd.read_csv(OUT/'nested_metrics.csv');counts=matched.change.value_counts()
    models={'audio':'音声のみ','fusion':'テキスト＋音声'};names={'old20_LOPO':'旧20名LOPO','all28_LOPO':'全28名LOPO','old20_to_new8':'旧20名学習→追加8名'}
    cross=[]
    for r in best[best['mode']=='fusion'].itertuples():
        cross.append([names[r.evaluation],r.shift_db,r.gap_seconds,r.min_speech_seconds]+[f'{met[(met.key==r.key)&(met.evaluation==e)&(met["mode"]=="fusion")].iloc[0].accuracy:.1%}' for e in evs])
    report=['# 最終報告：音声検出設定を探索すると精度は改善するか','',
      '## 結論','',
      f'妥当性を確認できる程度に限定した数値範囲で、重複を除く477設定を再抽出した。48設定では一部録音に発話が検出されず、参加者や回答を除外せずその設定全体を不採用にした。全員に適用できた{met.key.nunique()}設定を、音声のみ・テキスト＋音声の2モデル、3評価法で比較した。','',
      f'全28名の統合モデルは従来19/28名（67.9%）に対し、探索最高{int(winner.correct)}/28名（{winner.accuracy:.1%}）になった。設定は音量閾値{winner.shift_db:+g} dB、無音区切り{winner.gap_seconds:g}秒、最短発話{winner.min_speech_seconds:g}秒。この値は全員の評価結果を見て選んだ候補であり、汎化精度ではない。','',
      '## 探索方法','',
      '第1段階：従来閾値から−6～＋6 dB、無音区切り0.10～0.50秒、最短発話0.06～0.14秒の198設定。150設定が全録音で有効。\n第2段階：第1段階の全28名で有力な範囲を見て、−2～0 dBを0.25 dB刻み、区切り0.10/0.12/0.15/0.18/0.20/0.22/0.25秒、最短発話0.06/0.08/0.10/0.12/0.14秒の315設定。36設定は第1段階と重複し、結果の一致を確認した。','',
      'dBは録音ごとの従来の適応閾値に加える変更幅であり、絶対的な音圧ではない。全員・全質問・基準音声に同じ検出規則を適用。分類器は多クラスロジスティック回帰C=.1のまま、音声3特徴とテキスト2特徴、学習側だけで算出する補正・尺度変換、6回答の確信度加重平均を固定した。個人に合わせた閾値や正解ラベルの変更は行っていない。','',
      '## 精度の最高値（各評価で別々に事後選択）','',
      tab(['評価','モデル','正解数','Accuracy','Macro-F1','中Recall'],[[names[r.evaluation],models[r.mode],f'{r.correct}/{r.n}',f'{r.accuracy:.1%}',f'{r.macro_f1:.3f}',f'{r.middle_recall:.1%}'] for r in best.itertuples()]),'',
      '追加8名には高ラベルが存在しない。Macro-F1は比較仕様を統一して低・中・高の3クラスを指定し、未出現クラスのF1を0として含めているため、8名の値を20/28名の値と単純に横比較しない。','',
      '## 最高になった設定は他の集団でもよいか','',
      tab(['選んだ対象','音量変更dB','区切り秒','最短発話秒','旧20名','全28名','旧20→追加8名'],cross),'',
      '上記は同じ条件を固定して各学習・評価手順へ適用した結果。全28名LOPOと旧20→追加8名は別の評価で、前者は各追加者を評価する際に他の追加7名を学習に含む。追加8名の正解を見て設定を選んだ最高値を、新規データでの改善証拠としない。旧20名だけで選ぶ場合は上表の「旧20名LOPO」の行を参照する。','',
      '## 選択バイアスを抑えた検証','',
      '第1段階の有効150設定をすべて対象に、評価対象者を除いた残りの人だけで内側LOPOを行い、設定を選択してから外側評価者を推定した。音声3特徴・分類器など過去の研究設計の選択バイアスまでは除去できない。第2段階は第1段階の成績を見て範囲を絞った追加探索であり、これを含めたNestedの確証的性能は算出していない。','',
      tab(['評価','正解数','Accuracy','Macro-F1','中Recall'],[[r.evaluation,f'{r.correct}/{r.n}',f'{r.accuracy:.1%}',f'{r.macro_f1:.3f}',f'{r.middle_recall:.1%}'] for r in nm.itertuples()]),'',
      '## 全28名の最高候補の改善・悪化と安定性','',
      f'従来設定に比べ改善{counts.get("improved",0)}名、悪化{counts.get("worsened",0)}名。best28_changes.csvに個別結果を保存した。近隣条件（音量±0.25 dB・区切り±0.03秒・最短長±0.02秒、実際に試した組合せ）{len(near)}条件の精度は{near.accuracy.min():.1%}～{near.accuracy.max():.1%}、中央値{near.accuracy.median():.1%}だった。最高値だけでなくこのばらつきを評価する。','',
      '## 考察','',
      '1. 測定設定は分類に影響する。閾値を下げると小さい声が残りやすくなるが、息・背景音も残り得る。短い発話を除く長さや無音結合時間を変えると、最初の検出音、連続発話時間、内部発話割合が同時に変わる。基準音声も再処理するため、話者補正の値も変化する。どの変化が真の理解状態を反映したかは、精度だけでは分からない。','',
      '2. 同じ特徴・同じ分類器でも、録音の切り分け方で現在データの正解数は改善できた。ただし、最高条件が集団ごとに異なることとNestedの結果は、設定探索による現データへの適合を無視できないことを示す。今回の最高値を完成モデルの精度として提示するのは不適切。','',
      '3. 特に中クラスのRecallを併記する。Accuracyが上がっても中の識別が改善しない場合、低・高の正解が増えただけで、中理解度の課題は残っている。全28名の混同行列はcombined_best.csvに保存した。','',
      '4. 適切な数値範囲でも、0.25 dBや20 ms刻みで結果を見て選べば過適合は起こる。「100 dBのような極端な値ではない」ことは、選択の妥当性や未知被験者への再現性を保証しない。','',
      '## 次に固定するもの','',
      '今回の全28名最高候補は探索用候補として保存し、本番モデルを上書きしない。息・フィラー・椅子の音・小声を含む録音区間を、理解度や予測成績を見ずに聴取アノテーションし、従来設定と候補設定の検出誤りを比較する。その結果を踏まえて1条件を固定し、結果をまだ見ていない参加者でテキストのみとの比較を行う。','',
      '## 成果物・再現','',
      '- 探索スクリプト：search.py、refine.py\n- 集計：report.py、finalize.py\n- 全429有効条件：combined_metrics.csv\n- 被験者別推定：combined_predictions.csv\n- 最高条件：combined_best.csv\n- 最高条件の改善悪化：best28_changes.csv\n- 近隣設定：fine_neighbor_stability.csv\n- 第1段階のNested：nested_predictions.csv、nested_choices.csv、nested_metrics.csv\n- 特徴量：features.csv、refinement/features.csv\n- 測定と詳細評価：探索結果報告.md','',
      '追加探索実行：`./rakuten-env/bin/python 20261028/vad_parameter_search/refine.py --stage extract --workers 2`、続いて`--stage evaluate --workers 2`。最後に`./rakuten-env/bin/python 20261028/vad_parameter_search/finalize.py`。全原音・既存研究成果・正解ラベル・本番モデルは変更していない。']
    (OUT/'最終報告_探索と精度改善.md').write_text('\n'.join(report),encoding='utf-8')
    print(best.to_string(index=False));print('cross',cross);print('neighbors',len(near),near.accuracy.min(),near.accuracy.median(),near.accuracy.max());print('changes',counts.to_dict())

if __name__=='__main__':main()
