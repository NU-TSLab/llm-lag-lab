from pathlib import Path
import json
import pandas as pd
O=Path(__file__).resolve().parent
m=pd.read_csv(O/'metrics.csv').set_index('experiment')
s=json.loads((O/'three_way_result.json').read_text())
sel=pd.read_csv(O/'selected_conditions.csv')
def result(key):
    r=m.loc[key];return f'{r.accuracy:.1%}（{int(r.correct)}/{int(r.n)}）'
text=['# 「全部バラバラ」の意図別検証結果','',
'## 1. 学習・条件選択・評価の被験者を分離する','',
'対象は直近の「平均連続発話時間のみ」の音声モデル。テキストや他の音声特徴は使っていない。ロジスティック回帰を使用し、欠損値補完とRobustScalerは学習側だけで学習した。',
'候補は音声検出2設定×学習単位2方式×基準音声補正の有無×正則化Cの3値＝24条件。今回の評価対象者のラベルで条件を選ばない設計にした。',
'', '|比較|条件を選ぶデータ|学習|評価結果|','|---|---|---|---|',
f'|前回87.5%の条件を再現|過去の探索で決定済み|旧20名|{result("winner_fixed_old20_to_new8")}|',
f'|固定3分割|旧20名のうち6名|残り14名|{s["test_accuracy"]:.1%}（{s["test_correct"]}/8）|',
f'|旧20名内で条件選択後、追加8名を評価|旧20名の内側LOPO|選択後に旧20名全員|{result("old20_inner_selection_to_new8")}|',
f'|条件選択を含む旧20名LOPO|評価対象者を外した19名内|その19名|{result("nested_LOPO_old20")}|',
f'|条件選択を含む28名LOPO|評価対象者を外した27名内|その27名|{result("nested_LOPO_all28")}|','',
f'固定3分割（seed42）は従来の音声検出・6回答特徴の先行平均・基準音声補正なし・C=0.1を選択。選択用6名では{s["validation_accuracy"]:.1%}。選択後も14名学習のモデルを使用し、6名を学習へ戻していない。分割名簿はthree_way_result.json。',
'旧20名内LOPOは過去の最高音声検出・6回答特徴の先行平均・基準音声補正あり・C=0.3を選択した。この違いから、旧20名内で良い条件と追加8名で良い条件が一致しないことが分かる。ただし、候補探索全体の最適性は主張しない。','',
'## 2. 6回答をまとめず、回答ごとに評価する','',
'以下は補正なし・C=0.1の回答単位モデル。正解は被験者ラベルを6回答へ付けたもの。回答内容を個別に採点した正解ではないため、「その回答を理解していたか」の精度とは区別する。','',
'|分割|従来の音声検出|過去の最高音声検出|','|---|---:|---:|',
f'|旧20名で学習→追加8名48回答|{result("base_answer_old20_to_new8")}|{result("winner_answer_old20_to_new8")}|',
f'|28名を被験者単位で分離して168回答を評価|{result("base_answer_group_LOPO")}|{result("winner_answer_group_LOPO")}|',
f'|168回答をランダム6分割：同じ人が両側に入る|{result("base_answer_random_6fold")}|{result("winner_answer_random_6fold")}|','',
'ランダム分割は相手の意図を確認するための参考実験であり、未知被験者への精度として採用しない。学習数や分割数も違うため、精度差を人物混在のみの影響とみなさない。','',
'## 3. 結論と限界','',
'87.5%という固定候補の性能と、学習側だけで条件を選ぶ手順の性能は別物である。どちらを主張しているかを分けて報告する必要がある。学習と評価の同一人物混在だけでなく、評価結果に基づいた条件選択が問題となる。',
'全28名は過去に参照済みであり、候補の定義や特徴の選定には既存結果の影響が残る。今回の分離をしても完全な未見データにはならない。追加8名には高理解度者がいないため、高の性能も確認できない。',
'固定3分割では学習人数が14名となる影響がある。19/27名内の条件選択も小標本で不安定である。今回の低下だけから、音声特徴が無効・追加8名が悪いデータ・旧結果が全て誤りとは結論しない。',
'次の確認では、測定・特徴・補正・分類器・集約を固定して、結果未確認の参加者に適用する。','',
'## ファイル','',
'詳細方法：検証報告.md。予測：predictions.csv / three_way_predictions.csv。選択結果：selected_conditions.csv / three_way_candidates.csv。再実行順：run.py → three_way.py → summarize.py。既存コード・元音声は変更していない。']
(O/'意図別検証_要約.md').write_text('\n'.join(text)+'\n')
print('\n'.join(text))
