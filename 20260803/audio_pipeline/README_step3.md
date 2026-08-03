# ステップ3：階層DBへの音声特徴統合

## 結論

既存の `public.metadata`、`public.documents`、`public.sentence_difficulty` は変更せず、独立した `audio_integration` スキーマを追加するサイドカー方式を採用した。DDL、120件のDB投入用CSV、冪等な投入スクリプトを実装し、DBへ書き込まないドライランで検証した。

初回依頼の「指定フォルダ外のDBを編集しない」という制約を守るため、このステップでは実DBへDDL・INSERTを適用していない。適用コードは用意してあるが、実行には明示的な `--apply` と接続先環境変数が必要である。

## SELECT調査結果

`Perovskite_hier_DB` を読み取り専用トランザクションで確認した。

- `metadata`：40論文
- `documents`：3,691本文チャンク
- `documents.metadata_id` → `metadata.id` の外部キーあり
- `documents` は `domain`、`level`、`path`、`page`、`section`、`content_hash`、2048次元vectorを持つ
- `sentence_difficulty`：独立作成された90文
- `sentence_difficulty.participant_id`：全件NULL
- 120回答に一対一で対応する既存ノードは存在しない

現行81カラムの一覧は `step3_db_schema_snapshot.csv` に保存した。調査ではSELECT以外を実行していない。

## 直接カラム追加を採用しなかった理由

音声特徴は「論文」や「本文チャンク」の属性ではなく、「参加者が質問へ答えた回答」の属性である。同じ文書チャンクでも参加者・質問・録音によって音声特徴が変わるため、`documents` に直接追加すると次の問題が生じる。

- 参加者ごとの値を同じ文書へ上書きしてしまう
- 1回答が複数チャンクに関連する場合に値が重複する
- 文書検索と参加者評価の責務が混ざる
- 将来、別の特徴抽出バージョンを保持しにくい

このため、回答を新しい階層ノードとして登録し、必要な場合だけ多対多のリンクで本文チャンクへ関連付ける。

```text
分野 perovskite
├── 論文 metadata
│   └── 本文チャンク documents
└── 口頭試問回答 audio_responses
    └── 特徴セット audio_feature_sets（抽出バージョン別）
         └── 任意リンク response_document_links → documents
```

## 追加スキーマ

### `audio_integration.audio_responses`

回答ノード。決定的UUID、参加者ID、質問番号、質問トピック、音声ファイル名、文字起こしSHA-256だけを持つ。生音声や全文アノテーションは格納しない。

### `audio_integration.audio_feature_sets`

回答ごとの抽出済み数値特徴を保持する。主キーを `(response_id, extractor_version)` とし、同じ回答について将来の抽出方式を併存できる。ASRモデル、CER、時刻整合性、品質フラグも保持する。

### `audio_integration.response_document_links`

回答と既存本文チャンクの任意の多対多関連。`document_id` は `public.documents.id` を外部キー参照する。ステップ3では根拠のない関連を作らないため0件のままとし、後続の検索処理が関連度と方法を明示して登録できる構造だけを用意した。

## データ検証

- インポート行：120
- 参加者：20名、各6回答
- 質問：q1～q6、各20回答
- 決定的UUID：120件すべて一意
- 文字起こしハッシュ：120件すべて64桁
- 品質フラグあり：11件
- 既存publicテーブルを変更するDDL：0件
- 生音声・単語時刻アノテーションのDB格納：なし

## ファイル

- `step3_audio_schema.sql`：PostgreSQL用DDL
- `step3_prepare_db_import.py`：ステップ1・2成果物から投入CSVを生成
- `step3_audio_feature_import.csv`：120件のDB投入用データ
- `step3_load_audio_features.py`：ドライラン／明示適用ローダー
- `step3_db_schema_snapshot.csv`：SELECTで取得した現行スキーマ

## 実行方法

投入データ作成とドライランはDBを書き換えない。

```bash
rakuten-env/bin/python 20260803/audio_pipeline/step3_prepare_db_import.py
rakuten-env/bin/python 20260803/audio_pipeline/step3_load_audio_features.py
```

DB適用は、指定フォルダ外DBの変更許可を別途得た場合に限る。

```bash
PEROVSKITE_DATABASE_URL='postgresql://.../Perovskite_hier_DB' \
rakuten-env/bin/python 20260803/audio_pipeline/step3_load_audio_features.py --apply
```

ローダーは接続後に `current_database()` を検査し、DB名が厳密に `Perovskite_hier_DB` でなければ書き込みを拒否する。投入はトランザクション内で行い、失敗時はロールバックする。

## 次のステップとの関係

ステップ4の後期融合では `response_id` をキーに音声特徴を取得する。文書・語彙難易度の既存推定処理は変更せず、その出力 `p_T` と音声特徴から学習する `p_A` を最後に結合する。
