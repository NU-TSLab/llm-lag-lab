# 再採点得点と音声特徴の相関分析（2026-11-13）

最終結果は **validated_results/** を参照してください。

- [検証報告](validated_results/再採点得点_音声特徴相関_検証報告.md)
- [全群の相関結果](validated_results/correlations_all_groups.csv)
- [全28名の順位表](validated_results/primary_all28_ranked.csv)
- [図1：相関上位10特徴](validated_results/図1_28名_相関上位10特徴.png)
- [図2：旧20名・追加8名・全28名の比較](validated_results/図2_旧20名_追加8名_相関比較.png)
- [図3：従来3特徴の散布図](validated_results/図3_従来3特徴_散布図.png)

## 実装

- extract.py：元音声196件を再抽出。既存の区間検出・時間統計・転記補助関数を再利用。
- analyze.py：28名単位の相関、置換検定、多重比較補正、区間推定、感度分析、図表作成。
- verify.py：再採点算術、集約・補正式、相関係数、LOO範囲、SciPyとのBH補正一致を別計算で確認。

初回結果を保持したまま、特徴ごとに異なる有効人数の図中n表示と、n=6の副分析における1人除外時の計算を修正して validated_results/ に保存しました。主相関・検定・結論は初回から変更していません。今回は自動解析であり、新たな聴取確認は行っていません。初回のルート直下の相関表は最終結果として引用しないでください。

新しい相関解析出力は、未使用のサブフォルダを指定して再計算できます（再抽出済み196録音を入力として再利用）。

```bash
./rakuten-env/bin/python -B 20261113/weighted_score_audio_correlations/analyze.py --output-subdir repeat_001
./rakuten-env/bin/python -B 20261113/weighted_score_audio_correlations/verify.py
```

同名ファイル・同名出力フォルダは上書きしません。verify.pyも検証JSONの上書きを拒否します。元音声・既存得点・既存コードは変更していません。
