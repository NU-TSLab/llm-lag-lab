# 音声のみ／テキスト＋音声の理解度推定

## 作成したもの

|モデル|入力特徴|既存20名の固定条件LOPO|
|---|---|---|
|artifacts/audio_model.joblib|回答開始潜時近似・内部発話割合・連続発話時間|Accuracy 70%（14/20）、Macro-F1 0.688、中Recall 50%|
|artifacts/text_audio_model.joblib|音声3特徴＋文章難易度・専門語彙難易度|Accuracy 80%（16/20）、Macro-F1 0.795、中Recall 66.7%|

両モデルとも、通常会話の基準音声との相対差と質問補正を用い、多クラスロジスティック回帰で各回答の確率を算出する。6回答を確信度加重平均し、被験者単位の低・中・高を出力する。学習は元の20名120回答、教師ラベルはscore.csvの読解後テスト由来の分類。回答の正誤や事前知識そのものを測る確定モデルではない。

**70%・80%は過去探索で選んだ特徴・条件を同じ20名で検証した候補性能。新規被験者・新分野に保証される値ではない。** 特徴選択まで含む完全Nested LOPOではない。10ポイント差が一般に再現すると結論しない。通常会話音声は両モデルで必要。

## 1. 音声のみ：同じペロブスカイト設問の6音声を直接入力

作業場所は `/home/ts-lab/LLM/LLM_Main`。`/path/to/...` は実際のパスに置き換える。

```bash
./rakuten-env/bin/python 20261019/comprehension_models/predict.py \
  --audio /path/to/q1.wav /path/to/q2.wav /path/to/q3.wav \
          /path/to/q4.wav /path/to/q5.wav /path/to/q6.wav \
  --normal /path/to/normal.wav \
  --participant new001 --mode audio --domain perovskite \
  --output-dir 20261019/predictions/new001_audio
```

自動で使うPythonを切り替えるのではなく、上記の `./rakuten-env/bin/python` で既存仮想環境を明示している。実行中は音声抽出の進捗を表示する。再実行には空の出力フォルダを指定する。

6回答未満は、明示的に `--allow-partial` を追加すると診断用に実行できる。その場合、`predicted_label` は空欄、`provisional_label` に暫定結果を保存する。6回答で評価した性能を単一回答に流用しない。

## 2. 2モデルを同時に実行

`input_template.csv` を別名でコピーし、音声パスと数値を入力する。相対パスはCSVの場所から解釈する。各被験者・各セッションにq1～q6を1行ずつ置く。同じ人の別テーマはsession_idで区別する。

|列|内容|
|---|---|
|participant_id|被験者ID|
|session_id|テーマ・収録回の識別子。省略するとsession1|
|question_id|既存設問はq1～q6|
|answer_audio|その回答の音声ファイル|
|normal_audio|同じ人の通常会話の基準音声。1セッションで同じファイルを使う|
|sentence_score|学習時と同じ尺度・手法で算出した文章難易度|
|vocabulary_score|学習時と同じ尺度・手法で算出した専門語彙難易度|

```bash
./rakuten-env/bin/python 20261019/comprehension_models/predict.py \
  --manifest /path/to/inputs.csv --mode both --domain perovskite \
  --output-dir 20261019/predictions/cohort001_both
```

`--mode text_audio` で統合版のみ、`--mode audio` で音声版のみ。音声版では2つの難易度列は不要・空欄でもよい。統合版では欠損・無限値を拒否し、0で埋めない。

**テキスト＋音声版は、音声だけから自動で全文字起こし・難易度算出を行うシステムではない。** 新しい文字起こしは既存の文章難易度・専門語彙難易度処理に通し、その2値を渡す必要がある。学習時の保存済み指標を用いて学習しており、ASR、RAG、LLM、DB検索をこのスクリプトから自動実行しない。別テーマには対応する専門語彙DBや同尺度の採点手順が必要。無関係なDBや独自の0～1正規化を勝手に代用しない。

## 3. 新テーマ・異なる設問を入力する場合

新テーマのq1とペロブスカイトのq1は別の問題なので、旧質問の中央値をそのまま差し引かない。まず `--domain new` は既定の質問補正ではエラーになる。

質問補正を省略した**未検証の探索的適用**として実行する場合だけ、明示的に指定する。

```bash
./rakuten-env/bin/python 20261019/comprehension_models/predict.py \
  --manifest /path/to/new_theme_inputs.csv --mode both \
  --domain new --question-policy none \
  --output-dir 20261019/predictions/new_theme_exploratory
```

モデルは再学習せず使うが、質問補正を省くため学習時と入力分布が変わる。statusに `complete_exploratory_transfer` を記録し、精度70%・80%を引き継がない。音声版も新テーマでの妥当性は未確認。別の質問補正を作るなら評価対象と独立した校正データで方針を固定する。現在収集中のデータを見て補正・閾値を選ぶ場合、それを独立した最終評価と呼ばない。

同じ被験者の再収集は未知被験者評価ではなく、別テーマ・別セッションへの転移評価。被験者IDが学習データと一致する場合は警告する。IDを変えても独立性は生まれない。

## 4. 出力

- `participant_predictions.csv`：各モデルの被験者・セッション別ラベル、低・中・高の確率、回答数、適用状況。
- `answer_predictions.csv`：回答ごとの診断用ラベル・確率。これは回答ごとの内容正誤ではない。
- `extracted_features.csv`：抽出した回答・通常会話の特徴と入力値。
- `audio_quality_checks.csv`：録音時間、検出活動時間、ピーク、クリッピング率等。
- `prediction_metadata.json`：音声設定、モデル・入力ハッシュ、適用条件、警告。
- `注意事項.md`：その推定に関する注意点。

確率は校正済みの正解確率ではない。低確率時の自動保留閾値は未検証なので新設していない。無音・短すぎる音声、欠損特徴、重複設問、同一回答ファイルの重複、基準音声の欠如などはエラーで止める。ただし雑音だけの録音を完全検知するものではない。

## 5. 音声の収録条件

- 既存方式と同じく、1回答を1ファイルにする。質問者の声や長い待機音を含めない。
- 回答開始潜時は「録音開始から初回活動まで」の近似値。先頭の無音を任意に切り落とすと特徴が変わる。開始方法を既存収録と揃える。
- 本モデルの区切りは0.15秒。0.35秒での傾向検証は行ったが、分類性能は検証していないため、設定だけ変更してモデルへ投入しない。
- 音量ベースの活動検出であり、発話の意味上の区切りや真の思考時間を直接測るものではない。
- 基準は通常会話音声。読み上げ音声を代用すると条件が変わる。再収録で使う基準音声の種類も固定する。

## 6. 学習・検証

モデルは既に学習済み。入力のたびに学習しない。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
./rakuten-env/bin/python 20261019/comprehension_models/train_models.py
```

既存成果物があると停止する。意図的な再作成には `--overwrite` が必要。新データの正解ラベルは推定プログラムの入力として使用しない。

LOPOでは1人の全6回答を学習から除外し、通常会話との差の安定化定数、質問中央値、欠損補完、尺度変換、LRを残り19人のみで学習。最終保存モデルは全20人で学習。`artifacts/lopo_participant_predictions.csv` が評価結果であり、保存済み全学習モデルの再入力結果は評価精度ではない。

原音140件からの特徴再抽出一致、旧LOPO予測一致、保存前後の予測確率一致を検証した。`smoke_test_existing_data` は既存音声を入力した動作確認専用で、未知データの評価結果ではない。

```bash
./rakuten-env/bin/python 20261019/comprehension_models/test_models.py
```

必要パッケージはnumpy、pandas、scikit-learn、joblib、librosa、soundfile。既存rakuten-envで動作確認。新規パッケージのインストールや外部通信は行っていない。joblibは任意コードを実行し得るため、自作・信頼済みのモデルファイルだけをロードする。
