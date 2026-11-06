-- 実験データのスキーマ（時刻はすべて UTC の ISO8601）

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- 条件の割り付け表（置換ブロック法）。生成済みの系列をそのまま監査できるよう保存する
CREATE TABLE IF NOT EXISTS allocation (
    seq            INTEGER PRIMARY KEY,
    block          INTEGER NOT NULL,
    condition      TEXT NOT NULL CHECK (condition IN ('with', 'without')),
    participant_id INTEGER REFERENCES participants(id)
);

CREATE TABLE IF NOT EXISTS participants (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    code              TEXT NOT NULL UNIQUE,
    token             TEXT NOT NULL UNIQUE,
    condition         TEXT NOT NULL CHECK (condition IN ('with', 'without')),
    assignment_method TEXT NOT NULL,
    is_test           INTEGER NOT NULL DEFAULT 0,
    note              TEXT NOT NULL DEFAULT '',
    display_name      TEXT NOT NULL DEFAULT '',  -- 参加者がチャット一覧で付けた名前（空なら「チャット <code>」）
    excluded          INTEGER NOT NULL DEFAULT 0, -- 1 = 統計から除外（データは残す）
    exclusion_reason  TEXT NOT NULL DEFAULT '',
    phase             TEXT NOT NULL DEFAULT 'intro',
    created_via       TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    config_snapshot   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS phases (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id INTEGER NOT NULL REFERENCES participants(id),
    name           TEXT NOT NULL,
    time_limit_sec INTEGER,
    started_at     TEXT NOT NULL,
    ended_at       TEXT,
    end_reason     TEXT,
    UNIQUE (participant_id, name)
);

-- 1行 = ユーザー発話1回とシステム応答1回のやり取り
CREATE TABLE IF NOT EXISTS exchanges (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id  INTEGER NOT NULL REFERENCES participants(id),
    phase           TEXT NOT NULL,
    user_text       TEXT NOT NULL,
    user_sent_at    TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('pending', 'ok', 'error')),
    assistant_text  TEXT,
    assistant_at    TEXT,
    latency_ms      INTEGER,
    comprehension   TEXT,
    vocab_score     REAL,
    sentence_score  REAL,
    clarified_query TEXT,
    state_summary   TEXT,
    retrieved       TEXT,
    model_meta      TEXT,
    error           TEXT,
    estimation_trace  TEXT,   -- 理解度推定の過程（JSON）
    estimation_source TEXT    -- live = 応答時に推定 / backfill = 後から推定（記録のみ）
);

CREATE TABLE IF NOT EXISTS test_answers (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id INTEGER NOT NULL REFERENCES participants(id),
    test_name      TEXT NOT NULL,
    item_id        TEXT NOT NULL,
    item_version   TEXT NOT NULL,
    difficulty     TEXT,
    position       INTEGER,  -- 参加者に表示した順番（1始まり、出題順はランダム）
    selected       TEXT NOT NULL,
    correct        TEXT NOT NULL,
    exact          INTEGER NOT NULL,
    partial        REAL NOT NULL,
    answered_at    TEXT NOT NULL,
    UNIQUE (participant_id, test_name, item_id)
);

CREATE TABLE IF NOT EXISTS survey_answers (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id INTEGER NOT NULL REFERENCES participants(id),
    item_id        TEXT NOT NULL,
    item_version   TEXT NOT NULL,
    value          TEXT NOT NULL,
    answered_at    TEXT NOT NULL,
    UNIQUE (participant_id, item_id)
);

-- 操作・エラーの記録
CREATE TABLE IF NOT EXISTS events (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id INTEGER,
    type           TEXT NOT NULL,
    detail         TEXT,
    created_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_exchanges_participant ON exchanges (participant_id, phase);
CREATE INDEX IF NOT EXISTS idx_events_participant ON events (participant_id);

-- RAGChecker による応答ごとの評価（管理画面から実行）。正解は論文の全文から LLM で作った参照回答
CREATE TABLE IF NOT EXISTS rag_checks (
    exchange_id       INTEGER PRIMARY KEY REFERENCES exchanges(id),
    participant_id    INTEGER NOT NULL REFERENCES participants(id),
    status            TEXT NOT NULL,   -- ok / no_reference（論文に答えがない質問）/ error
    gt_answer         TEXT,            -- 参照回答（擬似正解）
    gt_papers         TEXT,            -- 参照回答の根拠にした論文（JSON）
    context_source    TEXT,            -- logged = 記録したチャンク / re_searched = 検索し直して再現
    contexts          TEXT,            -- 評価に使った資料のチャンク id（JSON）
    faithfulness      REAL,
    hallucination     REAL,
    precision         REAL,
    recall            REAL,
    f1                REAL,
    claim_recall      REAL,
    context_precision REAL,
    extra_metrics     TEXT,            -- RAGChecker のその他の指標（JSON）
    details           TEXT,            -- 主張と判定の結果（JSON）
    evaluator         TEXT,            -- 評価に使ったモデル・バージョン（JSON）
    error             TEXT,
    duration_sec      REAL,
    evaluated_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rag_checks_participant ON rag_checks (participant_id);

-- 対話の分析（管理画面から後で実行。応答には関係しない）
-- 発話の種類：LLM で自動分類し、管理画面で人が直せる（turn_type_manual が入っていればそちらを使う）
-- 応答の難しさ：ユーザの発話の理解度推定と同じ方法（文章難易度・専門語彙難易度）を応答文に当てはめた値
CREATE TABLE IF NOT EXISTS exchange_analysis (
    exchange_id       INTEGER PRIMARY KEY REFERENCES exchanges(id),
    participant_id    INTEGER NOT NULL REFERENCES participants(id),
    status            TEXT NOT NULL,      -- ok / error
    turn_type_auto    TEXT,               -- new / term / rephrase / deepen / other
    turn_type_raw     TEXT,               -- 分類 LLM の出力そのもの
    turn_type_manual  TEXT,               -- 人が直した値（なければ NULL）
    manual_at         TEXT,
    resp_sentence     REAL,               -- 応答の文章難易度（1〜3）
    resp_vocab        REAL,               -- 応答の専門語彙難易度（0〜3）
    resp_weighted     REAL,               -- 0.6 × 文章 + 0.4 × 専門語彙
    resp_level        TEXT,               -- 加重平均を 低/中/高 に分けた値
    resp_trace        TEXT,               -- 計算の過程（JSON。近い例文・語ごとの判定）
    analyzer          TEXT,               -- 分類・計算の方法と版（JSON）
    error             TEXT,
    analyzed_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_exchange_analysis_participant ON exchange_analysis (participant_id);
