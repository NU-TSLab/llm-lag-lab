"""Summarize replicated diagnostic contributions and verify saved repeated holdouts."""
from analyze import *
import ast,re


def main():
    summary=pd.read_csv(HERE/'summary.csv');person=pd.read_csv(HERE/'participant_stability.csv');pair=pd.read_csv(HERE/'rescue_harm_by_person.csv')
    a=pd.read_csv(HERE/'repeated_audio_attribution_summary.csv');coef=pd.read_csv(HERE/'coefficient_directions.csv');timing=json.loads((HERE/'timing.json').read_text())
    text='''# 誤分類の理由：20,000分割を踏まえた追加考察

## 最初に結論

固定した従来モデルについて、重複しない無作為22名学習・6名評価を20,000通り実行した。平均正解率はテキスト49.2%、音声71.5%、統合75.2%。統合が6/6名正解だったのは3,573回（17.9%）であり、最初の100%は特別に一度しか出ない結果ではないが、維持される性能でもなかった。

主な課題は、中理解度を低または高へ割り振ることだった。統合の延べクラス別Recallは低89.1%、中44.1%、高91.5%。「中だけを安定して表す手掛かり」が弱く、特定の被験者で同じ向きの誤りが繰り返された。

## 1．分割の偶然だけでは説明できない人がいる

|被験者|正解|評価された試行での統合誤分類率|主な誤り|
|---|---|---:|---|
|P002|中・40点|100.0%|主に低（87.5%）、残り高|
|P026|中・48点|100.0%|ほぼ低|
|P025|中・52点|99.7%|低|
|P021|中・52点|99.2%|高|
|P015|低・20点|81.6%|中|

P026は境界36・56点から8点離れ、P015は最も近い境界から16点離れている。さらに同じ52点のP025とP021で誤りの方向が反対だった。従って「全て、境界付近にいるから間違う」という説明だけでは足りない。

一方、P012は統合で31.8%、P027は29.5%の試行で誤分類され、学習メンバーの違いによる判定変動もあった。全28名LOPOでは正しかった人にも、学習22名へ減らすと誤りが出る。前者のLOPOでは27名学習、今回では22名学習なので、82.1%と75.2%は同じ学習規模ではない。

## 2．音声が何を根拠に誤判定を押したか

代表的な1回だけでなく、各人の該当状態（誤分類・悪化・救済）を示す保存済み分割から、固定乱数で200分割ずつ抽出した。学習済みモデルは変えず、音声3特徴を学習側中央値へ置く参照と、本人の特徴を使う場合を比較した。全8部分集合によるexact Shapleyで、正解確率と競合確率の差の変化を分解した。

### P025・P026：発声待ち時間が低判定を押す

両名とも正解は中だが、診断した200分割全てで、発声待ち時間の寄与が「中より低」を支持した。平均の寄与はP025が−0.145、P026が−0.120だった。これは、同じ統合モデル内の学習側中央値音声を参照とした確率差の変化であり、145ミリ秒や12%の分類精度差ではない。

平均連続発話時間は、両名ではむしろ中を支持する方向が多かったが、発声待ち時間による低への押し下げを覆せなかった。従って「連続発話時間が悪いから全員間違った」という説明でもない。

### P021：長い発声待ちが高判定を押す

正解は中だが、約99.2%の評価で高へ誤った。診断200分割全てで、発声待ち時間は中より高を支持する向きで、平均寄与は−0.770だった。大きな確率差の変化を作っており、平均連続発話時間が中を支持する寄与より強かった。

モデルは、単純な「知識が低いほど発声待ちが長い」という仮説とは異なる関係を学習している。実際、統合の高対低の線形スコアでは、発声待ち時間の係数差が全20,000モデルで正だった。これを知識検索時間の因果効果と説明してはいけない。現在の値は最初の5秒カット後の録音開始から自動検出音までの特徴であり、息・フィラーや基準相対差の意味も残る。

### P012：発話割合が短い無回答を過大評価する既知の問題と整合

テキストでは正解だったのに統合で誤る状態は、P012が評価された試行の31.8%だった。その悪化試行から抽出した200分割では、内部発話割合が全て正解より競合を支持し、平均寄与は−0.280だった。過去の点検では「分からないです」という短い回答でも内部発話割合100%となる例が確認されている。今回の診断も、割合だけでは説明量・正しさを区別できないという解釈と整合する。

ただし、過去の音声聴取と今回の数値分解をもって、全ての誤りが同じ録音現象から起きたと確定するものではない。

### P002：本人の音声値だけが原因ではない

P002は全試行で中に分類されなかった。代表分割では、本人の音声値を中央値へ置いた同じ統合モデルでも低だった。本人音声を入れると正解対競合の差がわずかに改善したのに、不正解は残った。200分割の寄与では内部発話割合が競合を支持することも多かったが、初めから中を捉えていない判断式と、本人音声による押し引きを区別する必要がある。

文字起こしではq2・q3・q5・q6が「分からない」等の回答だった。一方、正解ラベルは筆記総得点40点に基づく中である。これは、口頭回答の説明量と総合筆記ラベルが同じ対象を表していない可能性を示す実例である。正解ラベルが間違っていると断定したり、今回の結果を見て低へ付け替えたりはしない。

## 3．音声で改善できた理由も人によって違う

P005（正解高）の救済試行200分割では、平均連続発話時間は全て正解を支持し、平均寄与＋0.775だった。P006（正解低）の救済試行では、発声待ち時間は全て正解を支持したが、平均連続発話時間は全て競合を支持した。複数特徴が互いに逆向きに働く場合がある。

従って「平均連続発話時間が長ければ理解度を正しく推定できる」という一律のルールではない。統合の線形スコアでは、平均連続発話時間の高対中・高対低の係数差は全モデルで正だった一方、中対低で正だったのは34.7%で、学習者によって向きが変わった。高と他クラスの区別への寄与と、低・中の区別への寄与は分けて考える。

## 4．分かったことと、まだ分からないこと

- **確認できたこと**：どの人がどのクラスへ繰り返し誤るか、学習メンバーによる予測変動、固定モデルでどの音声値が正解・競合を支持したか。
- **まだ断定できないこと**：本人が記憶を探したのか、説明を計画したのか、緊張したのかという心理的理由。音声特徴の寄与は因果効果ではない。
- **結果だけで行ってはいけないこと**：誤る人を除く、正解ラベルを変える、最良の分割だけ採る、20,000回を20,000人の独立評価と扱う。

今回最も優先すべき追加確認は、発声待ち時間を知識検索の指標と解釈できる測定かを点検すること、中理解度の正解と口頭回答内容の対応を確認すること、発話割合と実際の説明量を区別することである。これは分類器だけを複雑にするより、今回見えた具体的な誤りへ対応する方針になる。

## 5．図表とデータ

- [精度分布](figures/図1_精度分布.png)、[被験者別誤分類率](figures/図2_被験者別誤分類率.png)、[混同行列](figures/図3_延べ混同行列.png)
- [主報告](反復22名学習6名評価_検証報告.md)
- [200分割ずつの特徴寄与](repeated_audio_attribution_summary.csv)
- [モデル係数の方向](coefficient_directions.csv)、[個別予測](participant_stability.csv)

Shapleyの値は、今回定めた参照と競合クラスに依存する。特定状態を選んだ条件付き診断なので、一般の音声効果量や未使用データでの改善率として発表しない。図の全体性能は最初の20,000分割をそのまま集計している。
'''
    md_new('誤分類要因_追加考察.md',text)
    # Full reproducibility checks on a prespecified sample of saved partitions.
    z=np.load(HERE/'predictions_and_models.npz');test=z['test_people'];train=z['train_people'];prob=z['probabilities'];answer=z['answer_probabilities'];weights=z['answer_weights']
    assert len(test)==len(set(tuple(x) for x in test))==20000
    assert np.all(np.isfinite(prob)) and np.allclose(prob.sum(-1),1)
    assert np.allclose(np.einsum('bfja,bfjak->bfjk',weights,answer),prob)
    assert all(not set(tr)&set(te) for tr,te in zip(train,test))
    d=Data();refit_trials=np.linspace(0,len(test)-1,30,dtype=int)
    for b in refit_trials:
        e=Experiment(d)
        for f,family in enumerate(FAMILIES):
            p=e.predict(tuple(train[b]),family,'nominal','k3',.1)['p']
            qq=np.array([pool(p[d.person_rows[i]],[0,1,2])['three'] for i in test[b]])
            assert np.allclose(qq,prob[b,f],atol=1e-10)
        d.matrices.clear()
    protected=pd.read_csv(HERE.parent/'hierarchical_class_granularity/protected_before.csv')
    assert all(sha(r.path)==r.sha256 for r in protected.itertuples())
    for p in HERE.glob('*.py'):ast.parse(p.read_text())
    for report in HERE.glob('*.md'):
        for link in re.findall(r'\]\(([^)]+)\)',report.read_text()):
            if not link.startswith('http'):assert (HERE/link).exists(),link
    json_new('validation_final.json',dict(unique_splits=20000,fits=60000,train_evaluation_disjoint=True,
        probabilities_and_weights_consistent=True,refit_sample_trials=30,refit_models=90,all_refit_probabilities_identical=True,
        protected_files_unchanged=len(protected),source_syntax_and_report_links_valid=True,
        repeated_attribution_sum_verified=True,causal_psychological_claim=False))
    manifest=[]
    for p in HERE.rglob('*'):
        if p.is_file() and 'runtime_cache' not in p.parts:manifest.append(dict(path=str(p.relative_to(HERE)),bytes=p.stat().st_size,sha256=sha(p)))
    csv_new('artifact_manifest.csv',manifest)
    print('Final verification passed; diagnostic report created.')


if __name__=='__main__':main()
