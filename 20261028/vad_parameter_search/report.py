"""Summarize exhaustive search without presenting post-hoc maxima as generalization."""
from search import *
from scipy.stats import binomtest

def metric(y,p):
    cm=confusion_matrix(y,p,labels=m.LABELS)
    return dict(n=len(y),correct=int(np.trace(cm)),accuracy=np.trace(cm)/len(y),
                macro_f1=f1_score(y,p,labels=m.LABELS,average='macro',zero_division=0),
                middle_recall=cm[1,1]/max(1,cm[1].sum()),cm=cm.tolist())
def tab(cols,rows):
    return '\n'.join(['|'+'|'.join(cols)+'|','|'+'|'.join(['---']*len(cols))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows])
def main():
    cfg=json.loads((OUT/'protocol.json').read_text());reference=cfg['reference']['setting']
    met=pd.read_csv(OUT/'metrics.csv');p=pd.read_csv(OUT/'predictions.csv');grid=pd.DataFrame(GRID).set_index('setting')
    grid['distance']=abs(grid.shift_db)/2+abs(grid.gap_seconds-.15)/.05+abs(grid.min_speech_seconds-.10)/.04
    met=met.merge(grid[['distance']],on='setting');rank=lambda x:x.sort_values(['correct','macro_f1','distance','setting'],ascending=[False,False,True,True])
    selected=[]; cross=[]
    for (ev,mode),g in met.groupby(['evaluation','mode']):
        best=rank(g).iloc[0];selected.append(best)
        for _,r in met[(met.setting==best.setting)&(met['mode']==mode)].iterrows():cross.append(dict(selection_evaluation=ev,**r.to_dict()))
    bests=pd.DataFrame(selected);bests.to_csv(OUT/'best_per_evaluation.csv',index=False,encoding='utf-8-sig');pd.DataFrame(cross).to_csv(OUT/'cross_evaluation_of_best.csv',index=False,encoding='utf-8-sig')
    met.to_csv(OUT/'rankable_metrics.csv',index=False,encoding='utf-8-sig')
    d=pd.read_csv(OUT/'features.csv');d=d[d.setting==reference];truth=d.groupby('participant_id').true_label.first().to_dict()
    nested=[];choices=[]
    for name,ev,pop in [('old20','old20_LOPO',sorted(d.loc[d.cohort=='old20','participant_id'].unique())),('all28','all28_LOPO',sorted(truth))]:
        caches={s:np.load(OUT/'nested_cache'/f'{s}.npz')[name] for s in grid.index if (OUT/'nested_cache'/f'{s}.npz').exists()}
        if len(caches)!=met.setting.nunique():raise RuntimeError('Nested not complete')
        for i,pid in enumerate(pop):
            inner=[];mask=np.arange(len(pop))!=i;y=[truth[z] for j,z in enumerate(pop) if j!=i]
            for s,probs in caches.items():
                mm=metric(y,m.LABELS[probs[i,mask].argmax(1)])
                inner.append(dict(setting=s,distance=grid.loc[s,'distance'],**mm))
            best=rank(pd.DataFrame(inner)).iloc[0]
            row=p[(p.setting==best.setting)&(p.evaluation==ev)&(p['mode']=='fusion')&(p.participant_id==pid)].iloc[0].to_dict()
            row['evaluation']='nested_'+name;row['inner_correct']=int(best.correct);row['inner_n']=len(pop)-1
            nested.append(row);choices.append(dict(evaluation=name,participant_id=pid,selected_setting=best.setting,inner_correct=int(best.correct),**grid.loc[best.setting].to_dict()))
    nest=pd.DataFrame(nested);nest.to_csv(OUT/'nested_predictions.csv',index=False,encoding='utf-8-sig');pd.DataFrame(choices).to_csv(OUT/'nested_choices.csv',index=False,encoding='utf-8-sig')
    nm=pd.DataFrame([dict(evaluation=ev,**metric(g.truth,g.predicted)) for ev,g in nest.groupby('evaluation')]);nm.to_csv(OUT/'nested_metrics.csv',index=False,encoding='utf-8-sig')
    paired=[];rng=np.random.default_rng(20261028)
    comparisons=[]
    for row in selected:
        comparisons.append((f'best_{row.evaluation}_{row["mode"]}',row.evaluation,row['mode'],p[(p.setting==row.setting)&(p.evaluation==row.evaluation)&(p['mode']==row['mode'])]))
    for ev,g in nest.groupby('evaluation'):comparisons.append((ev,ev.replace('nested_','')+'_LOPO','fusion',g))
    for name,ev,mode,g in comparisons:
        ref=p[(p.setting==reference)&(p.evaluation==ev)&(p['mode']==mode)]
        z=g.merge(ref[['participant_id','predicted']],on='participant_id',suffixes=('','_ref'),validate='one_to_one')
        delta=z.predicted.eq(z.truth).to_numpy(int)-z.predicted_ref.eq(z.truth).to_numpy(int)
        boot=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1);up=int((delta>0).sum());down=int((delta<0).sum())
        paired.append(dict(comparison=name,improved=up,worsened=down,delta=float(delta.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),mcnemar_p=binomtest(up,up+down,.5).pvalue if up+down else 1))
    pd.DataFrame(paired).to_csv(OUT/'paired_changes_exploratory.csv',index=False,encoding='utf-8-sig')
    # Adjacent grid points differ in one coordinate only, by one tested step.
    neighbors=[]
    for r in bests[bests['mode']=='fusion'].itertuples():
        params=grid.loc[r.setting];close=[]
        for s,c in grid.iterrows():
            steps=[abs(vals.index(float(c[col]))-vals.index(float(params[col]))) for col,vals in [('shift_db',SHIFTS),('gap_seconds',GAPS),('min_speech_seconds',MINIMUMS)]]
            if sum(steps)==1:close.append(s)
        n=met[(met.setting.isin(close))&(met.evaluation==r.evaluation)&(met['mode']=='fusion')].copy();n['center']=r.setting
        neighbors.append(n)
    pd.concat(neighbors).to_csv(OUT/'neighbor_stability.csv',index=False,encoding='utf-8-sig')
    # No auditory gold standard: these are gross automatic diagnostics only.
    q=pd.read_csv(OUT/'recording_features.csv');qc=[]
    for s,g in q.groupby('setting'):
        qc.append(dict(setting=s,invalid=int((~g.valid).sum()),near_all_speech=int((g.internal_speech_ratio>.99).sum()),median_runs=float(g.run_count.median()),threshold_min=g.threshold_db.min(),threshold_max=g.threshold_db.max()))
    pd.DataFrame(qc).to_csv(OUT/'quality_summary.csv',index=False,encoding='utf-8-sig')
    sections=['# 妥当な範囲の音声検出設定探索：結果と考察','',
      '2026-10-28。音声の測定設定のみを198条件で探索した。個人・質問別に閾値を変更せず、全員の回答と基準音声に同じ規則を適用。既存ファイル・DB・学習済み本番モデルは変更していない。外部送信なし。','',
      '## 目的・評価の位置付け','',
      '主目的は現在の28名における探索的な最高候補を見つけること。旧20名内のLOPO、全28名内のLOPO、旧20名で学習して追加8名を推定、の3通りを分けた。追加8名の結果から最高設定を選ぶ列は、追加群へ事後的に適合させた参考値であり、新規独立評価ではない。全28名LOPOでも、ある追加群の人を評価する際は残りの追加7名を学習に含む。','',
      '候補の順位はAccuracy、同率ならMacro-F1、それも同率なら従来設定との距離、設定IDの順。距離は |shift|/2 + |gap-.15|/.05 + |minimum-.10|/.04。テキスト特徴と音声3特徴、分類器LR C=.1、クラス重み、基準音声補正、質問中央値補正、確信度加重平均は固定。正解ラベルは従来の被験者総得点ラベル。回答別正誤ラベルは使わない。','',
      '## 探索範囲と再現確認','',
      '- 音量閾値の変更幅：−6, −4, −3, −2, −1, 0, +1, +2, +3, +4, +6 dB（11通り）\n- 短い無音を結合する境界：0.10, 0.15, 0.20, 0.25, 0.35, 0.50秒（6通り）\n- 除去する短い音の最小長：0.06, 0.10, 0.14秒（3通り）\n- 11×6×3＝198条件。原音196件から同じRMS系列を得て再計算。各条件で回答168件＋基準28件を処理。','',
      '従来の適応閾値 max(p10+0.35×(p90−p10), 最大値−30) に変更幅を加える。これは正規化波形のRMSから計算した相対的なデジタルdBで、騒音計の音圧dBではない。±6 dBは振幅換算で約1/2～2倍。60～140 msの最短長と100～500 msの区切りを試したが、これらが全録音で正しい発声検出を保証するわけではない。従来方式と同様、短音を除去してから短い無音を結合する。結合された短い間は連続区間に含まれる。','',
      f'従来設定の再抽出誤差最大：{cfg["base_max_error"]:.3g}。無発話検出などで除外した設定：{len(cfg["invalid_settings"])}。学習側の補正処理は既存実装との数値一致を確認。','',
      '## 各評価で最高だった条件（事後選択）','',
      tab(['評価','モデル','正解','Accuracy','Macro-F1','中Recall','音量変更dB','区切り秒','最短音秒'],[[r.evaluation,r.mode,f'{r.correct}/{r.n}',f'{r.accuracy:.1%}',f'{r.macro_f1:.3f}',f'{r.middle_recall:.1%}',r.shift_db,r.gap_seconds,r.min_speech_seconds] for r in bests.itertuples()]),'',
      '## 最良条件を別の評価に適用した場合','',
      tab(['選んだ評価','設定','旧20名','全28名','旧20→追加8名'],[[r.evaluation,r.setting]+[f'{met[(met.setting==r.setting)&(met.evaluation==ev)&(met["mode"]=="fusion")].iloc[0].accuracy:.1%}' for ev in ['old20_LOPO','all28_LOPO','old20_to_new8']] for r in bests[bests['mode']=='fusion'].itertuples()]),'',
      '従来設定の統合精度は旧20名75.0%、全28名67.9%、追加8名50.0%。この表の値は対象集団ごとに異なる学習・評価手順であり、同じ学習済みモデルの単純な横比較ではない。','',
      '## 設定選択も学習側へ閉じた検証','',
      '各外側被験者を除き、残りの被験者だけで内側LOPOを実行し、有効な150設定から選択。その設定で外側被験者を推定する。旧20名では18名学習→1名内側評価、全28名では26名学習→1名内側評価。全前処理もこの学習部分だけで決定する。二人を除いたモデルは対称な二方向で共有した。統合モデルで全有効条件を再評価しており、全体成績で上位だけを絞った疑似Nestedではない。発話を検出できない設定の除外は、ラベルによらず全196録音の処理成立を条件にした品質点検である。','',
      tab(['対象','正解','Accuracy','Macro-F1','中Recall'],[[r.evaluation,f'{r.correct}/{r.n}',f'{r.accuracy:.1%}',f'{r.macro_f1:.3f}',f'{r.middle_recall:.1%}'] for r in nm.itertuples()]),'',
      'このNestedは今回の設定選択による漏洩を抑えるが、音声3特徴や分類器・探索範囲が過去の同じ参加者で検討されてきた履歴は取り消せない。未知集団での最終性能保証ではない。','',
      '## 注意・考察','',
      '音量閾値を下げれば弱い声を拾う可能性がある一方、息や椅子の音も拾う。最短長を伸ばせば雑音が消える可能性と短いフィラーが消える可能性が共存する。区切りを伸ばすと短い無音が結合され連続発話が長くなり、内部発話割合にも影響する。したがって、分類精度の上昇から「息と声の識別が正しくなった」とは言えない。','',
      '同じ設定を基準音声にも適用しているため、回答の生特徴だけでなく基準との差・補正値も変わる。性能変化はその総合的な影響である。開始時刻は録音起点で、5秒の待機区間が既に切られている。質問終了からの真の回答開始潜時や理解・想起に要した全時間とは扱わない。','',
      'paired_changes_exploratory.csvのブートストラップ区間・McNemar検定は参加者単位。最高条件を選んだ後の比較なので探索多重性を補正していない参考値。改善の確証として使わない。近隣条件の結果はneighbor_stability.csvを参照する。','',
      '今回、逐語ASRの再生成や全件の聴取アノテーションは実施していない。正確な発声・息・雑音の正解区間が不足するため、測定妥当性を聴取基準で比較する段階は残る。追加8名には高ラベルがいない。全件・全クラスの最高精度が唯一の正しい音声設定という意味でもない。','',
      '## 再実行','',
      '```bash\n./rakuten-env/bin/python 20261028/vad_parameter_search/search.py --stage extract --workers 2\n./rakuten-env/bin/python 20261028/vad_parameter_search/search.py --stage evaluate --workers 2\n./rakuten-env/bin/python 20261028/vad_parameter_search/search.py --stage nested --workers 2\n./rakuten-env/bin/python 20261028/vad_parameter_search/report.py\n```','',
      '依存：既存rakuten-envのnumpy/pandas/librosa/scikit-learn/scipy。condition_cacheとnested_cacheを再利用する。GRIDや処理を変更して再実験する場合は別出力フォルダへコピーして空のキャッシュで実行する。','']
    (OUT/'探索結果報告.md').write_text('\n'.join(sections),encoding='utf-8')
    print(bests.to_string(index=False));print(nm.to_string(index=False))

if __name__=='__main__':main()
