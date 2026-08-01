# オープンキャンパス

オープンキャンパスの来場者対応を無人化するための対話システム（**オープンキャンパス無人化計画 / oc-mujinka**）のうち、
**回答生成サーバー側**をこのリポジトリで管理している。

来場者が Live2D キャラクター「もちたむ（仮）」に話しかけると、
高橋研究室の研究資料をもとに答え、資料に無い話題はふつうの会話として返す。

---

## 全体構成

```
[来場者]
   ↓ 音声 / テキスト
[oc-mujinka]  … Live2D フロント + Voicevox 音声合成（別リポジトリ）
   ↓ POST /query  {"query": "...", "history": [...]}
[rag_app_endpoint.py]  … このリポジトリ / localhost:60047
   ├─ PLaMo 埋め込み（pfnet/plamo-embedding-1b, CPU）
   ├─ HierRAG DB 検索（PostgreSQL + pgvector）
   ├─ 理解度推定（発話の難易度 → 説明の噛みくだき方を切り替え）
   └─ LLM 応答生成
        ↓
[spark.nu-tf-lab.jp/v1]  … OpenAI互換API / openai/gpt-oss-120b
```

フロント側は `output` を無加工で画面表示・音声合成に渡すため、
**表示に出したくないものをサーバー側で `output` に混ぜてはいけない**（CoT・デバッグ文字列など）。

---

## 応答モード

来場者は研究の話ばかりするわけではないため、発話に応じて2つのモードを自動で切り替える。

| モード | 条件 | 挙動 | 実測レイテンシ |
| --- | --- | --- | --- |
| `chat`（`smalltalk`） | あいさつ・相づちと判定（25文字以内・研究語なし・定型表現） | 検索も理解度推定もせず即応答 | 約 2-3 秒 |
| `chat`（`low_similarity`） | 検索したが上位類似度 < `RAG_CHAT_SCORE_THRESHOLD` | 資料を根拠にせず通常会話として応答 | 約 5-7 秒 |
| `rag` | 上位類似度が基準以上 | 資料を根拠に、理解度に合わせた文体で応答 | 約 10-20 秒 |

判定に使う類似度の実測分布（現DB）:

- 雑談・研究外の話題 … **0.55 - 0.61**
- 研究に関する質問 … **0.65 - 0.77**

既定のしきい値 `0.63` はこの谷に置いている。
上げると雑談寄り、下げるとRAG寄りになるので、DBを増やしたら測り直すこと。
`RAG_CHAT_FALLBACK=0` で雑談モードを丸ごと無効化でき、従来どおり常にRAG回答になる。

雑談モードでは理解度推定（DB照会＋固有表現抽出で約5秒）をスキップする。
レスポンスのキー自体は残り、`comprehension.skipped: true` が立つ。

---

## 起動

```bash
cd /home/ts-lab/LLM/LLM_Main
nohup ./rakuten-env/bin/python3 rag_app_endpoint.py >> rag_app.log 2>&1 &
curl http://localhost:60047/health   # {"status": "ok"}
```

接続情報（DB・LLMのURL・APIキー）は `.env` から読む。`.env` は Git 管理外。

---

## API

すべて JSON。CORS は全許可。

| メソッド | パス | 用途 |
| --- | --- | --- |
| GET | `/health` | 死活監視 |
| POST | `/query` | **本番用**。oc-mujinka が叩く。`/rag/respond` と同じ |
| POST | `/rag/search` | 検索結果だけ返す（しきい値調整・デバッグ用） |
| POST | `/comprehension/estimate` | 理解度推定だけ返す |

### `POST /query`

リクエスト:

```json
{
  "query": "脳波を使った研究はありますか",
  "history": [
    {"role": "user", "content": "こんにちは"},
    {"role": "assistant", "content": "こんにちは！..."}
  ]
}
```

- `history` は任意。省略しても動く。
- **ドメイン判定・検索に使うのは最新発話のみ。** 履歴を連結すると、あいさつや過去発話が
  混ざってドメイン分類が壊れ、本来ある資料を「ない」と誤答する。
- `history` がある場合だけ、最新発話を単独で意味が通る質問文へ書き換えてから検索する
  （代名詞の解決。例: 「その研究の手法は？」→「脳波を用いた画像提示時の脳活動測定の研究 手法」）。
  LLM呼び出しが1回増えるので、レイテンシ優先なら `RAG_QUERY_REWRITE=0`。

レスポンス:

```json
{
  "output": "はい、脳波（EEG）を用いた研究は多数あります。…",
  "mode": "rag",
  "chat_reason": null,
  "search_query": "脳波を使った研究はありますか",
  "rewritten_query": null,
  "state": {"selected_domain": "eeg", "comprehension": "中", "mode": "rag"},
  "rag": {"top_similarity": 0.735, "results": [], "context": "…"},
  "comprehension": {"comprehension": "中", "features": {}},
  "timings": {"total": 11.2}
}
```

- `output` … 最終回答のみ。フロントはこれだけを使う。
- `mode` … `"rag"` / `"chat"`、`chat_reason` … `"smalltalk"` / `"low_similarity"` / `null`。
- `rag.top_similarity` … しきい値の当たり具合を見るときはここ。

---

## HierRAG DB

`ragdb_hier`（PostgreSQL）に、論文を分割したチャンクと階層ラベルが入っている。

- `documents` … 514 チャンク（`content` / `embedding` / `domain` / `level`）
- `metadata` … 32 件（タイトル・著者・所属・発行日）

ドメインは以下の5つのみ。

| domain | チャンク数 |
| --- | --- |
| `railway` | 155 |
| `traffic` | 140 |
| `eeg` | 107 |
| `safety` | 75 |
| `image` | 37 |

**脳波もNIRSも `eeg` に同居している。** 粒度を分けたい場合はDB側の再分類が必要。

`level` は 1 / 2 / 3 の数値で、理解度推定と合わせて説明の噛みくだき方を決める。
別DB `ragdb` の `sentence_difficulty` は、発話そのものの難易度推定に使う。

---

## 主要ファイル

| ファイル | 役割 |
| --- | --- |
| `rag_app_endpoint.py` | HTTPサーバー本体。検索・理解度推定・モード判定 |
| `response_generator_oss.py` | プロンプト構築と応答生成（人格・RAG回答・雑談回答・クエリ書き換え） |
| `openwebui_client.py` | OpenAI互換APIクライアント。CoTを除いた最終回答のみを返す |
| `embedding_utils.py` | PLaMo 埋め込みモデルのロード |
| `specialized_utils.py` | 固有表現抽出・専門用語の難易度推定 |

---

## 環境変数

`.env` またはシェルで指定する。カッコ内は既定値。

| 変数 | 説明 |
| --- | --- |
| `RAG_APP_PORT` | 待ち受けポート（`60047`） |
| `RAG_CHAT_FALLBACK` | 雑談モードの有効・無効（`1`） |
| `RAG_CHAT_SCORE_THRESHOLD` | 雑談と判定する類似度の上限（`0.63`） |
| `RAG_SMALLTALK_MAX_CHARS` | 検索前に雑談と断定してよい文字数の上限（`25`） |
| `RAG_QUERY_REWRITE` | 履歴からのクエリ書き換え（`1`） |
| `RAG_SIMILARITY_THRESHOLD` | 検索結果を採用する類似度の下限（`0.6`） |
| `RAG_TOP_K` / `RAG_MAX_RESULTS` / `RAG_RELATED_LIMIT` | 検索件数（`10` / `3` / `2`） |
| `RAG_RESPONSE_MODEL` | 応答生成モデル（`openai/gpt-oss-120b`） |
| `RAG_RESPONSE_MAX_TOKENS` | 応答の最大トークン（`600`） |
| `RAG_HISTORY_MAX_TURNS` | プロンプトに載せる履歴のターン数（`10`） |

---

## 運用メモ

- 埋め込みは **CPU** で動かしている（`PlamoEmbedder(device="cpu")`）。GPUを他の実験に使うため。
- ベクトル検索は全チャンクをPythonに読み出してコサイン類似度を計算している。
  514チャンクでは約3秒。チャンクが数千規模になったら pgvector 側の索引検索へ移すこと。
- 当日は来場者を待たせないことが最優先。あいさつが2秒台で返るのは、
  この雑談モードが検索と理解度推定を丸ごと省いているため。
