# 音声理解度推論パッケージ

WAV音声から7個の音響特徴量を抽出し、保存済みの
`RobustScaler` と `LogisticRegression` で「低・中・高」を推論します。
評価（LOPO、グラフ、Excel確認）はこのフォルダの実行経路に含みません。

## 重要な制約

学習データは20参加者×6発話（120音声）で、正解ラベルは**参加者単位**です。
学習時は各参加者の6発話を平均してから分類器をfitしています。したがって、
最も学習条件に近い利用法は同一参加者の複数発話を
`predict_many()` へ渡す方法です。`predict_one()` による1発話推論も実行できますが、
学習時との分布差があり、精度は検証されていません。

また、`0618_features.csv` を当初生成した生音声特徴抽出コードはリポジトリに
残っていません。`feature_extraction.py` はCSVの列と既存記録を基に再構成された
抽出器です。特にVAD閾値、MFCCの細部は元処理との完全一致を保証できません。
本番利用前に、代表WAVで旧特徴値と照合して再学習することを推奨します。

## フォルダ構成

```text
audio_comprehension/
├── README.md
├── requirements.txt
├── .env.example
├── audio_model.pkl
├── audio_scaler.pkl
├── model_metadata.json
├── feature_extraction.py
├── inference.py
├── train_final_model.py
├── train_audio_classifier.py
├── embedding_utils.py
├── data/
│   ├── 0618_features.csv
│   └── score.csv
└── examples/
    └── predict_wav.py
```

`embedding_utils.py` は元の「理解度推定.py」がテキスト難易度計算で参照するため
参考として同梱しています。音声のみの推論には不要です。

## セットアップ

Python 3.11を推奨します。保存モデルは scikit-learn 1.6.1 で作成されています。

```bash
cd audio_comprehension
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Ubuntuで`soundfile`の読み込みに失敗する場合のみ、外部ソフトウェアを追加します。

```bash
sudo apt-get install libsndfile1
```

WAVにはffmpegは不要です。MP3/M4A等も扱う場合はffmpegを別途導入してください。

## 1件のWAVを推論

```bash
python examples/predict_wav.py /path/to/answer.wav
```

またはPythonから呼び出します。

```python
from audio_comprehension.inference import AudioComprehensionPredictor

predictor = AudioComprehensionPredictor()
result = predictor.predict_one("/path/to/answer.wav")
print(result)
```

出力例:

```json
{
  "label": "中",
  "score": 2.1,
  "probabilities": {"低": 0.15, "中": 0.60, "高": 0.25},
  "features": {"mean__MFCC7_標準偏差": 10.2},
  "warnings": ["single_utterance_out_of_training_unit"]
}
```

同じ参加者の複数発話を平均して推論する場合:

```python
result = predictor.predict_many([
    "/path/to/q1.wav",
    "/path/to/q2.wav",
    "/path/to/q3.wav",
    "/path/to/q4.wav",
    "/path/to/q5.wav",
    "/path/to/q6.wav",
])
```

## 前処理・特徴量

- `soundfile`で元チャンネル数を確認
- `librosa.load(..., sr=16000, mono=True)`で16 kHzへリサンプリングしモノラル化
- 振幅正規化は行わない
- RMS: `frame_length=2048`, `hop_length=512`
- 発話判定閾値:
  `max(RMSの65パーセンタイル×0.35, 最大RMS×0.03, 1e-5)`
- MFCC: `librosa.feature.mfcc(y=y, sr=16000, n_mfcc=13)`の既定値
- 空音声、非有限値、発話区間を検出できない音声はエラー

使用順序と計算方法:

1. `mean__MFCC7_標準偏差`: 第7 MFCC系列の全フレーム標準偏差
2. `mean__0.5秒超ポーズ数`: 連続非発話区間のうち0.5秒**超**の個数
3. `mean__MFCC11_最小`: 第11 MFCC系列の全フレーム最小値
4. `mean__MFCC6_標準偏差`: 第6 MFCC系列の全フレーム標準偏差
5. `mean__沈黙時間割合`: 非発話時間 / 総音声時間
6. `mean__最初の発話開始位置割合`: 最初の発話開始時刻 / 総音声時間
7. `mean__発話時間割合`: 発話時間 / 総音声時間

`RAW_FEATURE_COLUMNS`は上記から`mean__`を除いた同順序です。
`mean__`は1発話内の平均という意味ではなく、学習表で参加者の複数発話を
列ごとに平均したことを示します。

## モデル仕様

- 欠損値補完器: 保存モデルにはなし（学習対象7列に欠損がなかったため）
- RobustScaler: 中央値/IQR、`quantile_range=(25, 75)`
- LogisticRegression: `C=1.0`, L2, `solver=lbfgs`,
  `class_weight=balanced`, `max_iter=5000`, `random_state=42`
- pickle内クラス順: `["中", "低", "高"]`（scikit-learnの内部順）
- APIの確率順: 常に `["低", "中", "高"]` に並べ直す
- ラベル: 最大の`predict_proba()`を持つクラス
- 連続スコア:
  `1×P(低) + 2×P(中) + 3×P(高)`

pickleは信頼できる配布元のファイルだけを読み込んでください。pickleのロードは
任意コードを実行し得ます。本パッケージは同梱ファイルのSHA-256を
`model_metadata.json`で検証してからロードします。

## 最終モデルの再学習

```bash
python train_final_model.py \
  --features data/0618_features.csv \
  --scores data/score.csv \
  --output-dir retrained_model
```

7特徴量を参加者IDごとに平均し、`score.csv`の参加者単位ラベルを結合します。
特徴量選択は再実行せず、研究時に採用済みの7列を固定します。再学習時は
`SimpleImputer(strategy="median")`、`RobustScaler`、`LogisticRegression`
を1つのpipelineとして保存するため、新規実装ではこちらの形式を推奨します。

## 正解ラベルと統合スコア

`score.csv`には参加者単位のテスト点数と既成ラベルが保存されていますが、
点数からラベルを作った閾値・規則は残存資料にありません。観測範囲は
低=8～32、中=40～52、高=60～84ですが、これは定義閾値ではありません。

元評価コードの`低=1、中=2、高=3`は妥当な順序尺度化です。連続値が必要なら、
硬い`predict()`値より確率期待値を推奨します。ただし確率校正は未実施です。

テキスト50%・音声50%、および統合値の閾値1.3/2.2は評価コード内の実験設定で、
理論的根拠や独立検証の記録はありません。今回の音声APIには適用していません。
統合する場合は、検証データで重みと閾値を決め、テキスト・音声の各スコア尺度を
揃えてから行ってください。

## 秘密情報

音声のみの推論には秘密情報は不要です。テキスト難易度も組み込む場合は、
`.env.example`の環境変数を使用し、URLやパスワードをコードやGitへ保存しないで
ください。
