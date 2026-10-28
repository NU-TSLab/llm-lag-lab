"""Auditable finite-search optimum and honest limits; read-only source inspection."""
from run import *
from scipy.stats import binomtest
import joblib
def distance(c):
    return abs(c['alpha']-.35)/.075+abs(c['cap_db']-30)/5+abs(c['shift_db'])+abs(c['gap_seconds']-.15)/.05+abs(c['min_speech_seconds']-.1)/.02
def rank(df):return df.sort_values(['correct','macro_f1','middle_recall','distance','key'],ascending=[False,False,False,True,True])
def stats(y,p):
    cm=confusion_matrix(y,p,labels=m.LABELS)
    return dict(n=len(y),correct=int(np.trace(cm)),accuracy=np.trace(cm)/len(y),macro_f1=f1_score(y,p,labels=m.LABELS,average='macro',zero_division=0),middle_recall=cm[1,1]/max(1,cm[1].sum()),cm=cm.tolist())
def tab(cols,rows):return '\n'.join(['|'+'|'.join(cols)+'|','|'+'|'.join(['---']*len(cols))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows])
def payload(con,s):return json.loads(con.execute('SELECT payload FROM results WHERE setting=?',(s,)).fetchone()[0])
def main():
    con=sqlite3.connect(OUT/'results.sqlite3');grid=pd.read_csv(OUT/'search_grid.csv');count=con.execute('SELECT COUNT(*) FROM results').fetchone()[0]
    assert count==len(grid),(count,len(grid))
    metrics=[];quality=[];hashes=[]
    for setting,valid,blob in con.execute('SELECT * FROM results'):
        r=json.loads(blob);c=r['config'];quality.append(dict(**c,valid=valid,**r['qc']))
        if valid:
            hashes.append(r['features_sha256'])
            for row in r['summary']:metrics.append(dict(**c,key=key(c),distance=distance(c),**row))
    met=pd.DataFrame(metrics);qc=pd.DataFrame(quality);met.to_csv(OUT/'all_metrics.csv',index=False,encoding='utf-8-sig');qc.to_csv(OUT/'all_quality_checks.csv',index=False,encoding='utf-8-sig')
    best=pd.DataFrame([rank(g).iloc[0] for _,g in met.groupby(['evaluation','mode'])]);best.to_csv(OUT/'best_by_evaluation.csv',index=False,encoding='utf-8-sig')
    primary=met[(met.evaluation=='all28_LOPO')&(met['mode']=='fusion')];winner=rank(primary).iloc[0]
    ref_cfg=dict(alpha=.35,cap_db=30,shift_db=0,gap_seconds=.15,min_speech_seconds=.10);ref=met[met.key==key(ref_cfg)].iloc[0]
    baseline=payload(con,ref.setting);chosen=payload(con,winner.setting);met[met.setting==winner.setting].to_csv(OUT/'primary_candidate_cross_evaluation.csv',index=False,encoding='utf-8-sig')
    neighbor=primary[(abs(primary.alpha-winner.alpha)<1e-10)&(abs(primary.cap_db-winner.cap_db)<1e-10)&(abs(primary.shift_db-winner.shift_db)<=.250001)&(abs(primary.gap_seconds-winner.gap_seconds)<=.040001)&(abs(primary.min_speech_seconds-winner.min_speech_seconds)<=.020001)]
    neighbor.to_csv(OUT/'primary_neighbor_stability.csv',index=False,encoding='utf-8-sig')
    # Exact certificate: every eligible config occurs once in the primary evaluation and none exceeds max.
    assert primary.setting.nunique()==int(qc.valid.sum()) and not primary.setting.duplicated().any()
    cert=dict(attempted=count,eligible=int(qc.valid.sum()),invalid=int((qc.valid==0).sum()),unique_feature_arrays=len(set(hashes)),
              maximum_correct=int(winner.correct),n=28,maximum_accuracy=float(winner.accuracy),
              configurations_tied_accuracy=int(primary.correct.eq(winner.correct).sum()),selected_config=chosen['config'],
              comparison='finite_grid_all28_fusion',not_proven='global continuous optimum, other classifiers/features, acoustic correctness, unknown-person accuracy',
              all_evaluated=True,remaining=0,script_sha256=m.sha256(Path(__file__)))
    (OUT/'finite_optimum_certificate.json').write_text(json.dumps(cert,ensure_ascii=False,indent=2))
    rng=np.random.default_rng(20261028);rows=[];pairs=[]
    for ev in EVALS:
        for mode in MODES:
            a=chosen['predictions'][ev][mode];r=baseline['predictions'][ev][mode];assert a['ids']==r['ids'] and a['truth']==r['truth']
            y=np.array(a['truth']);pred=np.array(a['predicted']);orig=np.array(r['predicted']);delta=(y==pred).astype(int)-(y==orig).astype(int)
            for i,pid in enumerate(a['ids']):rows.append(dict(evaluation=ev,mode=mode,participant_id=pid,truth=y[i],baseline=orig[i],candidate=pred[i],change=int(delta[i]),**{f'prob_{lab}':a['probabilities'][i][j] for j,lab in enumerate(m.LABELS)}))
            boot=delta[rng.integers(0,len(y),(10000,len(y)))].mean(1);up=int((delta>0).sum());down=int((delta<0).sum())
            pairs.append(dict(evaluation=ev,mode=mode,improved=up,worsened=down,delta=float(delta.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),mcnemar_p=binomtest(up,up+down,.5).pvalue if up+down else 1))
    pd.DataFrame(rows).to_csv(OUT/'candidate_participant_changes.csv',index=False,encoding='utf-8-sig');pd.DataFrame(pairs).to_csv(OUT/'paired_exploratory_statistics.csv',index=False,encoding='utf-8-sig')
    # Minimal onset reference is user-reported approximate first vocalization, NOT full gold speech intervals.
    init();v,q=features(chosen['config']);orig,_=features(ref_cfg);d=G['d'];manual={('P001','q1'):.5,('P001','q3'):5,('P009','q3'):2.5,('P023','q2'):2,('P023','q3'):19,('P023','q5'):4,('P024','q2'):2,('P027','q3'):6}
    audit=[]
    for (pid,question),t in manual.items():
        i=np.flatnonzero((G['who']==pid)&(G['q']==question))[0];ri=G['aidx'][i]
        audit.append(dict(participant_id=pid,question_id=question,approximate_user_first_voice=t,baseline=orig[ri,0],candidate=v[ri,0],baseline_abs_error=abs(orig[ri,0]-t),candidate_abs_error=abs(v[ri,0]-t)))
    aud=pd.DataFrame(audit);aud.to_csv(OUT/'approximate_onset_audit_8.csv',index=False,encoding='utf-8-sig')
    for j,f in enumerate(F):d[f]=v[G['aidx'],j];d['normal_'+f]=v[G['nidx'],j]
    d.to_csv(OUT/'candidate_features_168.csv',index=False,encoding='utf-8-sig')
    # Save an explicitly exploratory candidate, leaving existing deployed models intact.
    prep_saved=m.fit_preprocessor(d)
    for mode in ['audio','text_audio']:
        x=m.transform(d,prep_saved,mode);clf=m.classifier().fit(x,d.true_label)
        bundle=dict(format_version=m.FORMAT_VERSION,pipeline=clf,preprocessor=prep_saved,mode=mode,
                    vad_parameters=chosen['config'],status='EXPLORATORY_UNVALIDATED_VAD_CANDIDATE',training_participants=28,
                    note='Use the custom threshold including shift_db; default extract_audio settings do not reproduce this candidate.')
        joblib.dump(bundle,OUT/f'exploratory_candidate_{mode}.joblib')
    # Replay winning OOF predictions independently through the existing DataFrame preprocessing path.
    replay=[]
    for pid in G['ids']:
        tr=d[d.participant_id.ne(pid)];te=d[d.participant_id.eq(pid)];xa,za=b.transform(tr,te,F)
        clf=m.classifier().fit(np.c_[tr[b.TEXT],xa],tr.true_label);p=m.aggregate(m.probabilities(clf,np.c_[te[b.TEXT],za]));replay.append(m.LABELS[p.argmax()])
    expected=chosen['predictions']['all28_LOPO']['fusion']['predicted'];assert replay==expected
    (OUT/'candidate_replay_verified.json').write_text(json.dumps(dict(same_28_predictions=True,correct=int(winner.correct),saved_models='Refit on all28; saved-model training accuracy is not reported as validation.'),ensure_ascii=False,indent=2))
    # Nested check is a separate predeclared coarse grid, not a validation of the fine-grid maximum.
    nc=json.loads((OUT/'nested_coarse_grid.json').read_text());nested=[];choices=[]
    for name,pop in [('old20',G['old']),('all28',G['ids'])]:
        usable={c['setting']:(c,np.load(OUT/'nested_coarse'/f'{c["setting"]}.npz')) for c in nc['grid']}
        usable={s:(c,z) for s,(c,z) in usable.items() if bool(z['valid'])}
        for i,pid in enumerate(pop):
            ix=np.arange(len(pop))!=i;y=[G['yt'][G['person'][p]] for j,p in enumerate(pop) if j!=i];cands=[]
            for s,(c,z) in usable.items():cands.append(dict(setting=s,key=key(c),distance=distance(c),**stats(y,m.LABELS[z[name+'_inner'][i,ix].argmax(1)])))
            picked=rank(pd.DataFrame(cands)).iloc[0];c,z=usable[picked.setting];pred=m.LABELS[z[name+'_outer'][i].argmax()]
            nested.append(dict(evaluation=name,participant_id=pid,truth=G['yt'][G['person'][pid]],predicted=pred,selected_setting=picked.setting));choices.append(dict(evaluation=name,participant_id=pid,**c))
    nest=pd.DataFrame(nested);nest.to_csv(OUT/'coarse_nested_predictions.csv',index=False,encoding='utf-8-sig');pd.DataFrame(choices).to_csv(OUT/'coarse_nested_choices.csv',index=False,encoding='utf-8-sig')
    nm=pd.DataFrame([dict(evaluation=ev,**stats(g.truth,g.predicted)) for ev,g in nest.groupby('evaluation')]);nm.to_csv(OUT/'coarse_nested_metrics.csv',index=False,encoding='utf-8-sig')
    # Per-cohort all28 results and error concentration.
    cohort=d.groupby('participant_id').cohort.first().to_dict();rr=pd.DataFrame(rows);rr['cohort']=rr.participant_id.map(cohort)
    cohort_metrics=[]
    for (ev,mode,co),g in rr.groupby(['evaluation','mode','cohort']):cohort_metrics.append(dict(evaluation=ev,mode=mode,cohort=co,**stats(g.truth,g.candidate)))
    pd.DataFrame(cohort_metrics).to_csv(OUT/'candidate_cohort_metrics.csv',index=False,encoding='utf-8-sig')
    start=json.loads((OUT/'execution.json').read_text())['start_utc'];end=json.loads((OUT/'search_completed.json').read_text())['completed_utc']
    if (OUT/'pause_checkpoint.json').exists():
        pause=json.loads((OUT/'pause_checkpoint.json').read_text())
        initial=max(0.,(datetime.fromisoformat(pause['last_commit_utc'])-datetime.fromisoformat(start)).total_seconds())
        active=initial+sum(json.loads(p.read_text()).get('active_seconds',0.) for p in (OUT/'sessions').glob('*.json'))
        elapsed=active/60
    else:elapsed=(datetime.fromisoformat(end)-datetime.fromisoformat(start)).total_seconds()/60
    titles={'old20_LOPO':'旧20名LOPO','all28_LOPO':'全28名LOPO','old20_to_new8':'旧20名学習→追加8名'};modes={'fusion':'テキスト＋音声','audio':'音声のみ'}
    primary_pairs=next(r for r in pairs if r['evaluation']=='all28_LOPO' and r['mode']=='fusion')
    cross=[]
    for r in best[best['mode']=='fusion'].itertuples():cross.append([titles[r.evaluation],r.alpha,r.cap_db,r.shift_db,r.gap_seconds,r.min_speech_seconds]+[f'{met[(met.setting==r.setting)&(met.evaluation==ev)&(met["mode"]=="fusion")].iloc[0].accuracy:.1%}' for ev in EVALS])
    report=['# 長時間探索：現データにおける最良設定と根拠','',
      f'探索開始：{start}、完了：{end}（UTC）。探索実行時間は約{elapsed:.1f}分（中断待機を除き、初回中断分は最終保存時刻までの概算）。全{count:,}設定の処理を完了。原音196件（回答168・基準28）を使用。元データ・既存モデル・研究用DBは変更していない。','',
      '## 結論と「最良」の意味','',
      f'全28名のテキスト＋音声、固定3音声特徴・固定LR C=.1・被験者LOPOという条件では、{int(winner.correct)}/28名、Accuracy {winner.accuracy:.1%}、Macro-F1 {winner.macro_f1:.3f}が今回の探索最高だった。比較可能な全{cert["eligible"]:,}設定を評価し、これを超える正解数の設定がなかったことをfinite_optimum_certificate.jsonとall_metrics.csvで確認できる。','',
      '証明できるのは、列挙した有限の設定集合・このデータ・このモデル・この評価指標に限定した最大値である。連続パラメーターの全域、他の音声モデルや特徴、他の正解基準まで含む唯一の最適性は証明していない。','',
      '## なぜこの範囲・方式を選んだか','',
      '- 第1部：従来閾値から−4～＋2 dBを0.125 dB刻み、無音区切り0.08～0.50秒を基本0.02秒刻み（0.15/0.25/0.35秒も追加）、短音除去0.04～0.16秒を0.01秒刻み。前回の有力域を含み、10 msのフレーム刻みに整合させた。\n- 第2部：分位点間の位置alpha=.20～.50、ピークからの許容幅20～40 dBも比較し、単なる固定オフセット以外の録音適応規則を調べた。\n- 前回の有効429設定も含め、前回最高を取りこぼさない。\n- LRの設定・特徴・基準補正・質問補正・6回答集約・正解ラベルは固定。これにより、今回の精度差を音声検出設定変更の総合的な効果として比較できる。','',
      '閾値 = max(p10 + alpha×(p90−p10), 最大RMS dB−cap_db) + shift_db。dBは正規化波形から計算した相対値で、校正済みの音圧ではない。無音を結合する前に短い活動区間を除去する。40 msの最小長は短い声も拾いやすい一方、雑音を拾う可能性があり、数値範囲が妥当そうなことと声の正解検出は別である。','',
      f'不成立設定は{cert["invalid"]:,}件。少なくとも1録音で活動区間がなくなったため、対象回答を落とすのではなく設定全体を不採用とした。同一の抽出値になる設定もあり、特徴配列の異なる有効設定数は{cert["unique_feature_arrays"]:,}。','',
      '主基準は全28名統合の正解数、同数ならMacro-F1、中Recall、従来設定への近さ、パラメーター文字列の順。距離は |alpha−.35|/.075 + |cap−30|/5 + |shift| + |gap−.15|/.05 + |minimum−.10|/.02。最高値に同点の条件はすべて保存した。','',
      '## 探索最高値（評価ごとに選択）','',
      tab(['評価','モデル','正解数','Accuracy','Macro-F1','中Recall'],[[titles[r.evaluation],modes[r.mode],f'{r.correct}/{r.n}',f'{r.accuracy:.1%}',f'{r.macro_f1:.3f}',f'{r.middle_recall:.1%}'] for r in best.itertuples()]),'',
      'これらはそれぞれの評価結果を見て選んだ事後的な最大値。追加8名は高ラベルがなく、3クラス指定Macro-F1では未出現高クラスを0として平均する。高クラスの性能を追加8名から検証したことにはならない。','',
      '## 候補設定を別の評価に適用した結果','',
      tab(['選択対象','alpha','cap dB','shift dB','区切り秒','最短秒','旧20名','全28名','旧20→追加8名'],cross),'',
      '全28名LOPOは、評価者以外の27名（追加群の他の参加者を含む）を学習する。旧20→追加8名と同じ条件の評価ではない。追加8名は既に繰り返し結果を確認しており、独立の最終評価セットとは扱えない。','',
      '## 主候補の改善・悪化と近傍安定性','',
      f'従来19/28名から改善{primary_pairs["improved"]}名・悪化{primary_pairs["worsened"]}名。主候補と同じalpha/capで、shift±0.25 dB、区切り±0.04秒、最短長±0.02秒の{len(neighbor)}設定は{neighbor.accuracy.min():.1%}～{neighbor.accuracy.max():.1%}、中央値{neighbor.accuracy.median():.1%}。最大正解数に並んだ設定数は{cert["configurations_tied_accuracy"]}。','',
      f'参加者ペアの探索的差のブートストラップ95%区間は[{primary_pairs["ci_low"]:.1%}, {primary_pairs["ci_high"]:.1%}]、McNemar p={primary_pairs["mcnemar_p"]:.4g}。全条件から選んだ後の値なので、多重探索を考慮した改善の証拠にはしない。個別の改善・悪化・混同行列はCSVを参照。','',
      '## 設定選択自体の検証（別の粗い144候補）','',
      '探索開始付近に定義したalpha3×cap3×shift4×gap2×minimum2の144候補で、被験者を外側評価から除いた学習側だけの内側LOPOによって設定を選んだ。これは20,989設定の最高候補の汎化性能ではない。候補選択を評価者から分離するとどうなるかを見る補助検証である。','',
      tab(['評価','正解数','Accuracy','Macro-F1','中Recall'],[[r.evaluation,f'{r.correct}/{r.n}',f'{r.accuracy:.1%}',f'{r.macro_f1:.3f}',f'{r.middle_recall:.1%}'] for r in nm.itertuples()]),'',
      '## 実際の発声を正しく測れているか','',
      f'ユーザー確認済み8回答の「最初の発声」の概数と比較した平均絶対差は、従来{aud.baseline_abs_error.mean():.3f}秒、主候補{aud.candidate_abs_error.mean():.3f}秒だった。これは一部の旧群・概数の監査で、全区間の正解注釈ではない。息・雑音・フィラーの区別が全件で正しいとは言えない。','',
      '録音開始は質問提示から5秒後を起点に切り出された区間であり、検出開始時刻を質問終了からの真の回答開始潜時とは呼ばない。短いフィラーを残すことと実質的回答開始を測ることも別である。','',
      '## 根拠として答えられること／答えられないこと','',
      '- なぜこの設定か：同じデータ・モデル・LOPO分割で全候補を比較した主指標の最大値だから。設定を人別・質問別に変更していない。\n- なぜ分類が変わったか：検出区間が変わり、発声待ち時間・連続発話時間・内部発話割合、および同じ人の基準音声との差が変わったため。心理的な理解・想起の原因を断定したものではない。\n- データ漏洩はないか：各固定設定の学習・補正には評価者を含めない。ただし設定選択には全体結果を使うので、探索選択バイアスは意図的に含む。\n- 他の方法より最良か：今回固定した特徴・LR以外は比較していないため言えない。\n- あとは未知被験者だけか：予測方式の候補は固定・保存できるが、音声区間の測定妥当性と正解ラベルが表す概念の確認は残る。','',
      '## 再現・引き継ぎ','',
      '```bash\n./rakuten-env/bin/python 20261028/extended_vad_search/run.py prepare\n./rakuten-env/bin/python 20261028/extended_vad_search/run.py selftest\n./rakuten-env/bin/python 20261028/extended_vad_search/run.py run --workers 2\n./rakuten-env/bin/python 20261028/extended_vad_search/nested_check.py\n./rakuten-env/bin/python 20261028/extended_vad_search/analyze.py\n```','',
      'results.sqlite3に全試行の設定・品質・確率・予測・成績を保存。途中再開可能。ただしコードやデータを変更する場合は別フォルダで実行すること。モデルファイルは探索用候補として28名全員で再学習したもので、学習データへの正答率を評価値として報告していない。音声抽出には候補の独自閾値を使用する必要があり、既存のデフォルトextract_audioへそのまま渡しても再現しない。','',
      '出力：finite_optimum_certificate.json（有限探索最大値の照合）、all_metrics.csv（全成績）、best_by_evaluation.csv、candidate_participant_changes.csv、candidate_features_168.csv、primary_neighbor_stability.csv、approximate_onset_audit_8.csv、coarse_nested_metrics.csv、exploratory_candidate_audio.joblib、exploratory_candidate_text_audio.joblib。','']
    (OUT/'長時間探索_最終報告.md').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps(cert,ensure_ascii=False,indent=2));print(best.to_string(index=False));print(nm.to_string(index=False))

if __name__=='__main__':main()
