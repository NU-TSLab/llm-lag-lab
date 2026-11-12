# ▶️ analysis_v2/common.py
# - 分析スクリプト（analysis_v2）で共通に使う読み込み（2026-11-12）。実験の DB は読み取り専用（mode=ro&immutable=1）で開き、書き込まない
# - 実験が終わってから実行する（実験中の DB を immutable で開くと、書き込み途中の内容を読むことがある）

import csv
import json
import os
import sqlite3
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
sys.path.insert(0, TS)

DEFAULT_DB = os.path.join(TS, "instance_v2", "experiment.db")
OUT = os.getenv("EXP_ANALYSIS_OUT", os.path.join(HERE, "out"))  # 確認用に出力先を変えられる
CODING = os.path.join(OUT, "coding")
CHAT_PHASES = ("chat1", "chat2")


def connect(path: str) -> sqlite3.Connection:
    if not os.path.exists(path):
        raise SystemExit(f"DB がありません: {path}")
    conn = sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro&immutable=1", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def parse_iso(s: str | None):
    return datetime.fromisoformat(s) if s else None


def _json(s):
    try:
        return json.loads(s) if s else {}
    except (TypeError, ValueError):
        return {}


def participants(conn, include_unfinished=False, include_test=False) -> list[dict]:
    """集計の対象：テスト用・除外の印が付いた人を除く。既定では最後まで終えた人（phase = done）だけ"""
    rows = conn.execute("SELECT * FROM participants ORDER BY id").fetchall()
    out = []
    for r in rows:
        if (r["is_test"] and not include_test) or r["excluded"]:
            continue
        if r["phase"] != "done" and not include_unfinished:
            continue
        d = dict(r)
        d["config"] = _json(r["config_snapshot"]).get("config", {})
        out.append(d)
    return out


def exchanges(conn, pid: int) -> list[dict]:
    """応答が返った発話（status = ok）を時間順に。meta・trace は dict にする"""
    rows = conn.execute("SELECT * FROM exchanges WHERE participant_id = ? AND status = 'ok' ORDER BY id", (pid,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["meta"] = _json(r["model_meta"])
        d["trace"] = _json(r["estimation_trace"])
        d["prompt_version"] = d["meta"].get("prompt_version")
        out.append(d)
    return out


def with_prev(exs: list[dict], carry_history_to_chat2=False) -> list[dict]:
    """各発話に、直前のシステムの応答（同じ質問の時間の中。2回目に履歴を引き継ぐ設定なら 1回目から続ける）と、
    それより前の応答すべてを付ける"""
    out, prior = [], {}
    for e in exs:
        ctx = prior.setdefault("all" if carry_history_to_chat2 else e["phase"], [])
        e = dict(e, prev_assistant=ctx[-1] if ctx else "", prior_assistant=list(ctx),
                 turn_no=sum(1 for x in out if x["phase"] == e["phase"]) + 1)
        ctx.append(e["assistant_text"] or "")
        out.append(e)
    return out


def phases(conn, pid: int) -> dict:
    return {r["name"]: dict(r) for r in conn.execute("SELECT * FROM phases WHERE participant_id = ?", (pid,))}


def survey(conn, pid: int) -> dict:
    return {r["item_id"]: r["value"] for r in conn.execute("SELECT item_id, value FROM survey_answers WHERE participant_id = ?", (pid,))}


def tests(conn, pid: int) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM test_answers WHERE participant_id = ? ORDER BY id", (pid,))]


def read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str, rows: list[dict], fields: list[str] | None = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = fields or (list(rows[0].keys()) if rows else [])
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # Excel で開けるよう BOM 付き
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def db_arg(parser):
    parser.add_argument("--db", default=DEFAULT_DB, help=f"実験の DB（既定：{DEFAULT_DB}）")
    parser.add_argument("--include-unfinished", action="store_true", help="最後まで終えていない参加者も含める")
    parser.add_argument("--version-prefix", default=None,
                        help="この文字列で始まる prompt_version の発話だけで動いた参加者に限る（版が混ざった参加者を除く）")
    return parser


def select(conn, args) -> list[dict]:
    ps = participants(conn, include_unfinished=args.include_unfinished)
    if args.version_prefix:
        keep = []
        for p in ps:
            vs = {e["prompt_version"] for e in exchanges(conn, p["id"])}
            if vs and all((v or "").startswith(args.version_prefix) for v in vs):
                keep.append(p)
        ps = keep
    return ps
