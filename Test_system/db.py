# ▶️ db.py
# - SQLite への接続・初期化・条件割り付け

import json
import os
import random
import secrets
import sqlite3
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCHEMA_PATH = os.path.join(BASE_DIR, "schema.sql")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value)


def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=10, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 10000")
    return conn


def init_db(db_path: str) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = connect(db_path)
    try:
        with open(SCHEMA_PATH, encoding="utf-8") as f:
            conn.executescript(f.read())
        # 既存 DB への列追加（データは消さない）
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(test_answers)")}
        if "position" not in cols:
            conn.execute("ALTER TABLE test_answers ADD COLUMN position INTEGER")
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(exchanges)")}
        if "estimation_trace" not in cols:
            conn.execute("ALTER TABLE exchanges ADD COLUMN estimation_trace TEXT")
        if "estimation_source" not in cols:
            conn.execute("ALTER TABLE exchanges ADD COLUMN estimation_source TEXT")
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(participants)")}
        if "display_name" not in cols:
            conn.execute("ALTER TABLE participants ADD COLUMN display_name TEXT NOT NULL DEFAULT ''")
        if "excluded" not in cols:
            conn.execute("ALTER TABLE participants ADD COLUMN excluded INTEGER NOT NULL DEFAULT 0")
        if "exclusion_reason" not in cols:
            conn.execute("ALTER TABLE participants ADD COLUMN exclusion_reason TEXT NOT NULL DEFAULT ''")
        # 割り付け系列のシードは DB ごとに一度だけ生成し、以後は変えない
        conn.execute(
            "INSERT OR IGNORE INTO meta (key, value) VALUES ('allocation_seed', ?)",
            (str(secrets.randbits(48)),),
        )
        conn.execute(
            "INSERT OR IGNORE INTO meta (key, value) VALUES ('created_at', ?)", (now_iso(),)
        )
    finally:
        conn.close()


def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def allocate_condition(conn: sqlite3.Connection, block_size: int) -> tuple[int, str]:
    """置換ブロック法で次の未使用枠を返す（呼び出し側のトランザクション内で使う）。
    各ブロックには「あり」「なし」が同数含まれ、ブロック内の順序はシードから決まる。"""
    if block_size < 2 or block_size % 2:
        raise ValueError("allocation_block_size は 2 以上の偶数にしてください")
    row = conn.execute(
        "SELECT seq, condition FROM allocation WHERE participant_id IS NULL ORDER BY seq LIMIT 1"
    ).fetchone()
    if row:
        return row["seq"], row["condition"]

    seed = get_meta(conn, "allocation_seed")
    last = conn.execute("SELECT MAX(block) AS b, MAX(seq) AS s FROM allocation").fetchone()
    block = (last["b"] + 1) if last["b"] is not None else 0
    seq0 = (last["s"] + 1) if last["s"] is not None else 1
    conditions = ["with", "without"] * (block_size // 2)
    random.Random(f"{seed}:{block}").shuffle(conditions)
    for i, cond in enumerate(conditions):
        conn.execute(
            "INSERT INTO allocation (seq, block, condition) VALUES (?, ?, ?)",
            (seq0 + i, block, cond),
        )
    return seq0, conditions[0]


def allocate_alternate(conn: sqlite3.Connection) -> tuple[int, str]:
    """交互の割り付け（呼び出し側のトランザクション内で使う）。
    本番参加者の人数が少ない方の条件を割り当て、同数なら直前の参加者と逆の条件にする。
    削除で人数がずれても自動的に釣り合いが戻る。最初の1人は「あり」"""
    counts = dict(conn.execute(
        "SELECT condition, COUNT(*) FROM participants WHERE is_test = 0 GROUP BY condition").fetchall())
    n_with, n_without = counts.get("with", 0), counts.get("without", 0)
    if n_with != n_without:
        condition = "with" if n_with < n_without else "without"
    else:
        last = conn.execute(
            "SELECT condition FROM participants WHERE is_test = 0 ORDER BY id DESC LIMIT 1").fetchone()
        condition = "without" if last and last["condition"] == "with" else "with"
    seq = (conn.execute("SELECT MAX(seq) FROM allocation").fetchone()[0] or 0) + 1
    # block = -1 は「ブロックを使わない割り付け」の印
    conn.execute("INSERT INTO allocation (seq, block, condition) VALUES (?, -1, ?)", (seq, condition))
    return seq, condition


def next_code(conn: sqlite3.Connection, prefix: str) -> str:
    """参加者番号を発行する（呼び出し側のトランザクション内で使う）。
    削除された番号は再利用しない（同じ番号が別人を指すと記録が混同されるため）"""
    key = f"next_code_{prefix}"
    value = get_meta(conn, key)
    if value is None:
        row = conn.execute(
            "SELECT MAX(CAST(SUBSTR(code, 2) AS INTEGER)) FROM participants WHERE code LIKE ?", (f"{prefix}%",)
        ).fetchone()
        value = str((row[0] or 0) + 1)
    n = int(value)
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, str(n + 1)))
    return f"{prefix}{n:03d}"


def log_event(conn: sqlite3.Connection, participant_id: int | None, type_: str, detail=None) -> None:
    conn.execute(
        "INSERT INTO events (participant_id, type, detail, created_at) VALUES (?, ?, ?, ?)",
        (participant_id, type_, json.dumps(detail, ensure_ascii=False) if detail is not None else None, now_iso()),
    )
