# ▶️ experiment.py
# - 参加者の実験フロー（段階遷移・タイマー・チャット・テスト・アンケート）
# - UI やモデル実行から独立させ、ここだけで実験の規則を決める

import hashlib
import json
import os
import secrets
import subprocess
import time
from datetime import datetime, timedelta, timezone

import db
from items import ordered_test_items, public_survey_items, public_test_items, score_answer, test_count
from model_client import ModelError
from turn_analysis import TURN_TYPES

# guide = 質問のしかたの説明（時間制限なし。「質問を始める」で chat1 へ進み、そこから質問時間を計る）
PHASES = ["intro", "guide", "chat1", "test1", "chat2", "test2", "survey", "done"]
CHAT_PHASES = ("chat1", "chat2")
TEST_PHASES = ("test1", "test2")
TIMEOUT_GRACE_SEC = 1.0
MAX_DISPLAY_NAME = 50


class FlowError(Exception):
    """参加者の操作が現在の段階と合わないときのエラー（HTTP ステータス付き）"""

    def __init__(self, message: str, status: int = 409):
        super().__init__(message)
        self.status = status


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=db.BASE_DIR, capture_output=True, text=True, timeout=5
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", db.BASE_DIR], cwd=db.BASE_DIR,
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() + ("+uncommitted" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _file_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


class Experiment:
    def __init__(self, cfg: dict, test_items: dict, survey_items: dict, model_client):
        self.cfg = cfg
        self.test_items = test_items
        self.survey_items = survey_items
        self.model = model_client
        marker = cfg.get("screen_marker") or {}
        if set(marker) != {"with", "without"} or marker["with"] == marker["without"]:
            raise ValueError("config.json の screen_marker には with / without に異なる値を設定してください")
        self.db_path = os.path.join(db.BASE_DIR, cfg["db_path"])
        db.init_db(self.db_path)

    def conn(self):
        return db.connect(self.db_path)

    # ---------- 参加者 ----------

    def time_limit(self, phase: str):
        return {"chat1": self.cfg.get("chat1_time_limit_sec"),
                "chat2": self.cfg.get("chat2_time_limit_sec")}.get(phase)

    def snapshot(self) -> dict:
        """参加者作成時点の設定。あとから同じ条件を再現するために保存する"""
        return {
            "config": self.cfg,
            "git_commit": _git_commit(),
            "source_hashes": {
                f: _file_hash(os.path.join(db.BASE_DIR, f))
                for f in ("app.py", "experiment.py", "items.py", "model_server.py", "prompts.py")
            },
            "test_items": {"version": self.test_items["version"], "sha256": self.test_items["sha256"],
                           "is_sample": bool(self.test_items.get("is_sample")),
                           "per_test": self.test_items.get("per_test"), "source_csv": self.test_items.get("source_csv")},
            "survey_items": {"version": self.survey_items["version"], "sha256": self.survey_items["sha256"]},
            "model_server": self.model.info(),
        }

    def create_participant(self, via: str, is_test: bool = False, condition: str | None = None,
                           note: str = "") -> dict:
        snapshot = json.dumps(self.snapshot(), ensure_ascii=False)
        conn = self.conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if is_test:
                if condition not in ("with", "without"):
                    raise FlowError("テスト用参加者には条件を指定してください", 400)
                seq, method = None, "manual(test)"
                prefix = "T"
            else:
                if self.cfg.get("allocation_method", "alternate") == "permuted_block":
                    seq, condition = db.allocate_condition(conn, int(self.cfg["allocation_block_size"]))
                    method = f"permuted_block(size={self.cfg['allocation_block_size']}, seq={seq})"
                else:
                    seq, condition = db.allocate_alternate(conn)
                    method = f"alternate(seq={seq})"
                prefix = "P"
            code = db.next_code(conn, prefix)
            token = secrets.token_urlsafe(18)
            cur = conn.execute(
                """INSERT INTO participants
                   (code, token, condition, assignment_method, is_test, note, phase, created_via,
                    created_at, config_snapshot)
                   VALUES (?, ?, ?, ?, ?, ?, 'intro', ?, ?, ?)""",
                (code, token, condition, method, 1 if is_test else 0, note, via, db.now_iso(), snapshot),
            )
            pid = cur.lastrowid
            if seq is not None:
                conn.execute("UPDATE allocation SET participant_id = ? WHERE seq = ?", (pid, seq))
            db.log_event(conn, pid, "participant_created", {"via": via, "method": method})
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        return {"id": pid, "code": code, "token": token}

    def _participant(self, conn, token: str):
        p = conn.execute("SELECT * FROM participants WHERE token = ?", (token,)).fetchone()
        if not p:
            raise FlowError("参加者が見つかりません", 404)
        return p

    def _phase_row(self, conn, pid: int, name: str):
        return conn.execute(
            "SELECT * FROM phases WHERE participant_id = ? AND name = ?", (pid, name)
        ).fetchone()

    def _advance(self, conn, p, reason: str, ended_at: str | None = None) -> str:
        """現在の段階を終了し、次の段階を開始する（トランザクション内で呼ぶ）。
        ended_at を渡すと終了時刻をその値にする（時間切れの時刻など）。次の段階は今の時刻から始まる"""
        cur_phase = p["phase"]
        now = db.now_iso()
        conn.execute(
            "UPDATE phases SET ended_at = ?, end_reason = ? "
            "WHERE participant_id = ? AND name = ? AND ended_at IS NULL",
            (ended_at or now, reason, p["id"], cur_phase),
        )
        nxt = PHASES[PHASES.index(cur_phase) + 1]
        conn.execute("UPDATE participants SET phase = ? WHERE id = ?", (nxt, p["id"]))
        if nxt != "done":
            conn.execute(
                "INSERT OR IGNORE INTO phases (participant_id, name, time_limit_sec, started_at) "
                "VALUES (?, ?, ?, ?)",
                (p["id"], nxt, self.time_limit(nxt), now),
            )
        db.log_event(conn, p["id"], "phase_change", {"from": cur_phase, "to": nxt, "reason": reason})
        return nxt

    def _elapsed(self, phase_row) -> float:
        started = db.parse_iso(phase_row["started_at"]).timestamp()
        return time.time() - started

    def _has_pending(self, conn, pid: int, phase: str) -> bool:
        return conn.execute(
            "SELECT 1 FROM exchanges WHERE participant_id = ? AND phase = ? AND status = 'pending'",
            (pid, phase),
        ).fetchone() is not None

    def _expire_stale_pending(self, conn, pid: int) -> None:
        """サーバー停止などで応答待ちのまま残った発話をエラー扱いにする"""
        limit = float(self.cfg["model_timeout_sec"]) + 30
        for row in conn.execute(
            "SELECT id, user_sent_at FROM exchanges WHERE participant_id = ? AND status = 'pending'", (pid,)
        ).fetchall():
            if time.time() - db.parse_iso(row["user_sent_at"]).timestamp() > limit:
                conn.execute(
                    "UPDATE exchanges SET status = 'error', error = ? WHERE id = ?",
                    ("応答待ちのまま時間切れ（サーバー停止の可能性）", row["id"]),
                )
                db.log_event(conn, pid, "stale_pending_expired", {"exchange_id": row["id"]})

    def _timeout_end(self, conn, pid: int, phase: str, phase_row, limit: float) -> str:
        """時間切れの終了時刻：開始＋制限時間。締め切り前に送った質問の応答がそれより後に届いていれば、その時刻。
        （画面を閉じて後から開き直しても、その間の時間を質問時間に含めないため）"""
        deadline = db.parse_iso(phase_row["started_at"]) + timedelta(seconds=limit)
        last = conn.execute(
            "SELECT MAX(assistant_at) FROM exchanges WHERE participant_id = ? AND phase = ? AND status = 'ok'",
            (pid, phase)).fetchone()[0]
        end = max(deadline, db.parse_iso(last)) if last else deadline
        return min(end, datetime.now(timezone.utc)).isoformat(timespec="milliseconds")

    def _check_timeout(self, conn, p):
        """時間制限つきの段階で制限を過ぎていれば、応答待ちがない限り次の段階へ進める"""
        limit = self.time_limit(p["phase"])
        if p["phase"] not in CHAT_PHASES or not limit:
            return p
        row = self._phase_row(conn, p["id"], p["phase"])
        if row and self._elapsed(row) >= limit and not self._has_pending(conn, p["id"], p["phase"]):
            conn.execute("BEGIN IMMEDIATE")
            fresh = conn.execute("SELECT * FROM participants WHERE id = ?", (p["id"],)).fetchone()
            if fresh["phase"] == p["phase"]:
                self._advance(conn, fresh, "timeout", self._timeout_end(conn, p["id"], p["phase"], row, limit))
            conn.execute("COMMIT")
            return conn.execute("SELECT * FROM participants WHERE id = ?", (p["id"],)).fetchone()
        return p

    # ---------- 参加者画面の状態 ----------

    def state(self, token: str) -> dict:
        conn = self.conn()
        try:
            p = self._participant(conn, token)
            self._expire_stale_pending(conn, p["id"])
            p = self._check_timeout(conn, p)
            phase = p["phase"]
            out = {"code": p["code"], "display_name": p["display_name"], "phase": phase, "phases": PHASES,
                   # 画面の目印（意味を持たない記号のみ送る。対応表は config.json の screen_marker）
                   "marker": self.cfg["screen_marker"][p["condition"]],
                   "test_count": test_count(self.test_items),
                   "chat1_time_limit_sec": self.time_limit("chat1")}
            # 実験名（研究の狙いがわかる）は参加者に送らない
            if phase in CHAT_PHASES:
                row = self._phase_row(conn, p["id"], phase)
                limit = self.time_limit(phase)
                elapsed = self._elapsed(row)
                out["time_limit_sec"] = limit
                out["remaining_sec"] = max(0.0, limit - elapsed) if limit else None
                out["elapsed_sec"] = elapsed
                out["messages"] = self._messages(conn, p["id"], phase)
                out["pending"] = self._has_pending(conn, p["id"], phase)
            elif phase in TEST_PHASES:
                out["items"] = public_test_items(ordered_test_items(self.test_items, phase, p["token"]))
            elif phase == "survey":
                out["items"] = public_survey_items(self.survey_items["items"])
            return out
        finally:
            conn.close()

    def _messages(self, conn, pid: int, phase: str) -> list[dict]:
        msgs = []
        for r in conn.execute(
            "SELECT * FROM exchanges WHERE participant_id = ? AND phase = ? ORDER BY id", (pid, phase)
        ).fetchall():
            msgs.append({"role": "user", "content": r["user_text"], "at": r["user_sent_at"]})
            if r["status"] == "ok":
                msgs.append({"role": "assistant", "content": r["assistant_text"], "at": r["assistant_at"]})
            elif r["status"] == "error":
                msgs.append({"role": "error", "content": "応答の生成に失敗しました。もう一度送信してください。"})
        return msgs

    # ---------- 管理者による除外・削除 ----------

    def set_excluded(self, pid: int, excluded: bool, reason: str = "") -> dict:
        """統計からの除外を切り替える。データは消さない"""
        reason = " ".join((reason or "").split())[:200]
        conn = self.conn()
        try:
            p = conn.execute("SELECT * FROM participants WHERE id = ?", (pid,)).fetchone()
            if not p:
                raise FlowError("参加者が見つかりません", 404)
            conn.execute("UPDATE participants SET excluded = ?, exclusion_reason = ? WHERE id = ?",
                         (1 if excluded else 0, reason if excluded else "", pid))
            db.log_event(conn, pid, "excluded" if excluded else "exclusion_cleared", {"reason": reason})
            return {"id": pid, "excluded": excluded, "exclusion_reason": reason if excluded else ""}
        finally:
            conn.close()

    def delete_participant(self, pid: int, confirm_code: str) -> dict:
        """参加者とその記録をすべて削除する。確認のため参加者番号の入力を求める。
        割り付けの枠は空けて次の参加者が使う（条件の人数の釣り合いを保つため）。番号は再利用しない"""
        conn = self.conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            p = conn.execute("SELECT * FROM participants WHERE id = ?", (pid,)).fetchone()
            if not p:
                raise FlowError("参加者が見つかりません", 404)
            if (confirm_code or "").strip().upper() != p["code"]:
                raise FlowError(f"確認のため参加者番号（{p['code']}）を正しく入力してください", 400)
            counts = {}
            for table in ("rag_checks", "exchange_analysis", "exchanges", "test_answers", "survey_answers", "phases", "events"):
                counts[table] = conn.execute(f"DELETE FROM {table} WHERE participant_id = ?", (pid,)).rowcount
            slot = conn.execute("SELECT seq FROM allocation WHERE participant_id = ?", (pid,)).fetchone()
            conn.execute("UPDATE allocation SET participant_id = NULL WHERE participant_id = ?", (pid,))
            conn.execute("DELETE FROM participants WHERE id = ?", (pid,))
            # 誰を削除したかの記録だけは残す（対話内容などの中身は残さない）
            db.log_event(conn, None, "participant_deleted", {
                "code": p["code"], "condition": p["condition"], "is_test": bool(p["is_test"]),
                "freed_allocation_seq": slot["seq"] if slot else None, "deleted_rows": counts,
            })
            conn.execute("COMMIT")
            return {"code": p["code"], "deleted_rows": counts, "freed_allocation_seq": slot["seq"] if slot else None}
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def rename(self, token: str, name: str) -> str:
        """チャット一覧での表示名を変更する（空文字で既定の名前に戻す）。実験の段階には影響しない"""
        name = " ".join((name or "").split())  # 改行・連続空白をまとめる
        if len(name) > MAX_DISPLAY_NAME:
            raise FlowError(f"名前は{MAX_DISPLAY_NAME}文字以内にしてください", 400)
        conn = self.conn()
        try:
            p = self._participant(conn, token)
            conn.execute("UPDATE participants SET display_name = ? WHERE id = ?", (name, p["id"]))
            db.log_event(conn, p["id"], "rename", {"from": p["display_name"], "to": name})
            return name
        finally:
            conn.close()

    def start(self, token: str) -> None:
        conn = self.conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            p = self._participant(conn, token)
            if p["phase"] != "intro":
                raise FlowError("すでに開始しています")
            conn.execute(
                "INSERT OR IGNORE INTO phases (participant_id, name, time_limit_sec, started_at) "
                "VALUES (?, 'intro', NULL, ?)", (p["id"], db.now_iso()),
            )
            self._advance(conn, p, "start_button")
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def begin_chat(self, token: str) -> str:
        """説明（guide）を読み終えて、1回目の質問を始める。ここから質問時間を計る"""
        conn = self.conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            p = self._participant(conn, token)
            if p["phase"] != "guide":
                raise FlowError("現在は説明の段階ではありません")
            nxt = self._advance(conn, p, "begin_button")
            conn.execute("COMMIT")
            return nxt
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    # ---------- チャット ----------

    def _history_for_model(self, conn, pid: int, phase: str) -> list[dict]:
        phases = ["chat1", "chat2"] if (phase == "chat2" and self.cfg.get("carry_history_to_chat2")) else [phase]
        hist = []
        for r in conn.execute(
            f"SELECT user_text, assistant_text FROM exchanges WHERE participant_id = ? "
            f"AND phase IN ({','.join('?' * len(phases))}) AND status = 'ok' ORDER BY id",
            (pid, *phases),
        ).fetchall():
            hist.append({"role": "user", "content": r["user_text"]})
            hist.append({"role": "assistant", "content": r["assistant_text"]})
        return hist

    def chat(self, token: str, text: str) -> dict:
        text = (text or "").strip()
        if not text:
            raise FlowError("質問を入力してください", 400)
        if len(text) > 2000:
            raise FlowError("質問は2000文字以内にしてください", 400)

        conn = self.conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            p = self._participant(conn, token)
            phase = p["phase"]
            if phase not in CHAT_PHASES:
                raise FlowError("現在は質問できる段階ではありません")
            row = self._phase_row(conn, p["id"], phase)
            limit = self.time_limit(phase)
            if limit and self._elapsed(row) >= limit:
                raise FlowError("質問時間が終了しました")
            if self._has_pending(conn, p["id"], phase):
                raise FlowError("前の質問への応答を待っています")
            history = self._history_for_model(conn, p["id"], phase)
            cur = conn.execute(
                "INSERT INTO exchanges (participant_id, phase, user_text, user_sent_at, status) "
                "VALUES (?, ?, ?, ?, 'pending')",
                (p["id"], phase, text, db.now_iso()),
            )
            ex_id = cur.lastrowid
            conn.execute("COMMIT")
            condition, pid = p["condition"], p["id"]
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            conn.close()
            raise

        # モデル呼び出しはトランザクションの外で行う（他の参加者の書き込みを止めない）
        t0 = time.perf_counter()
        try:
            result = self.model.query(history + [{"role": "user", "content": text}], condition)
        except ModelError as e:
            latency = int((time.perf_counter() - t0) * 1000)
            conn.execute(
                "UPDATE exchanges SET status = 'error', error = ?, latency_ms = ? WHERE id = ?",
                (str(e), latency, ex_id),
            )
            db.log_event(conn, pid, "model_error", {"exchange_id": ex_id, "error": str(e)})
            conn.close()
            raise FlowError("応答の生成に失敗しました。もう一度送信してください。", 502)

        latency = int((time.perf_counter() - t0) * 1000)
        meta = {k: result.get(k) for k in ("timings_sec", "condition", "prompt_version", "pipeline_version",
                                           "query_processing", "regenerated",
                                           "degenerate", "ends_with_question",
                                           "comprehension_used_in_response", "estimation_method",
                                           "specialized_terms", "classification_raw")}
        conn.execute(
            """UPDATE exchanges SET status = 'ok', assistant_text = ?, assistant_at = ?, latency_ms = ?,
               comprehension = ?, vocab_score = ?, sentence_score = ?, clarified_query = ?,
               state_summary = ?, retrieved = ?, model_meta = ?, estimation_trace = ?,
               estimation_source = ? WHERE id = ?""",
            (result["response"], db.now_iso(), latency, result.get("comprehension"),
             result.get("vocab_score"), result.get("sentence_score"), result.get("clarified_query"),
             result.get("state_summary"), json.dumps(result.get("retrieved"), ensure_ascii=False),
             json.dumps(meta, ensure_ascii=False),
             json.dumps(result["estimation_trace"], ensure_ascii=False) if result.get("estimation_trace") else None,
             "live" if result.get("comprehension") else None, ex_id),
        )
        conn.close()
        # 参加者には応答本文だけを返す（条件や推定結果は見せない）
        return {"response": result["response"]}

    def record_backfill_estimate(self, exchange_id: int, est: dict) -> bool:
        """後から推定した理解度を記録する（推定を記録していない発話だけ。応答には関係しない）"""
        conn = self.conn()
        try:
            cur = conn.execute(
                """UPDATE exchanges SET comprehension = ?, vocab_score = ?, sentence_score = ?,
                   estimation_trace = ?, estimation_source = 'backfill'
                   WHERE id = ? AND status = 'ok' AND comprehension IS NULL""",
                (est["comprehension"], est["vocab_score"], est["sentence_score"],
                 json.dumps(est["trace"], ensure_ascii=False), exchange_id))
            if cur.rowcount:
                pid = conn.execute("SELECT participant_id FROM exchanges WHERE id = ?", (exchange_id,)).fetchone()[0]
                db.log_event(conn, pid, "estimate_backfilled", {"exchange_id": exchange_id, "comprehension": est["comprehension"]})
            return bool(cur.rowcount)
        finally:
            conn.close()

    def record_analysis(self, exchange_id: int, participant_id: int, result: dict | None, error: str | None = None) -> None:
        """対話の分析の結果を記録する。人が直した発話の種類（turn_type_manual）は上書きしない"""
        rd = (result or {}).get("response_difficulty") or {}
        conn = self.conn()
        try:
            conn.execute(
                """INSERT INTO exchange_analysis (exchange_id, participant_id, status, turn_type_auto, turn_type_raw,
                       resp_sentence, resp_vocab, resp_weighted, resp_level, resp_trace, analyzer, error, analyzed_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(exchange_id) DO UPDATE SET status = excluded.status, turn_type_auto = excluded.turn_type_auto,
                       turn_type_raw = excluded.turn_type_raw, resp_sentence = excluded.resp_sentence,
                       resp_vocab = excluded.resp_vocab, resp_weighted = excluded.resp_weighted, resp_level = excluded.resp_level,
                       resp_trace = excluded.resp_trace, analyzer = excluded.analyzer, error = excluded.error,
                       analyzed_at = excluded.analyzed_at""",
                (exchange_id, participant_id, "error" if result is None else "ok",
                 (result or {}).get("turn_type"), (result or {}).get("turn_type_raw"),
                 rd.get("sentence_score"), rd.get("vocab_score"), rd.get("weighted"), rd.get("level"),
                 json.dumps(rd.get("trace"), ensure_ascii=False) if rd.get("trace") else None,
                 json.dumps((result or {}).get("analyzer"), ensure_ascii=False) if result else None,
                 error, db.now_iso()))
        finally:
            conn.close()

    def set_turn_type(self, exchange_id: int, turn_type: str | None) -> None:
        """発話の種類を人が直す（None で直した値を消し、自動の分類に戻す）"""
        if turn_type is not None and turn_type not in TURN_TYPES:
            raise FlowError("発話の種類が不正です", 400)
        conn = self.conn()
        try:
            row = conn.execute("SELECT participant_id FROM exchanges WHERE id = ?", (exchange_id,)).fetchone()
            if not row:
                raise FlowError("発話が見つかりません", 404)
            conn.execute(
                """INSERT INTO exchange_analysis (exchange_id, participant_id, status, turn_type_manual, manual_at, analyzed_at)
                   VALUES (?, ?, 'manual', ?, ?, ?)
                   ON CONFLICT(exchange_id) DO UPDATE SET turn_type_manual = excluded.turn_type_manual,
                       manual_at = excluded.manual_at""",
                (exchange_id, row["participant_id"], turn_type, db.now_iso() if turn_type else None, db.now_iso()))
            db.log_event(conn, row["participant_id"], "turn_type_set", {"exchange_id": exchange_id, "turn_type": turn_type})
        finally:
            conn.close()

    def finish_chat(self, token: str) -> str:
        conn = self.conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            p = self._participant(conn, token)
            phase = p["phase"]
            if phase not in CHAT_PHASES:
                raise FlowError("現在は質問の段階ではありません")
            if self._has_pending(conn, p["id"], phase):
                raise FlowError("応答を待っています。応答が届いてから終了してください")
            limit = self.time_limit(phase)
            ended_at = None
            if limit:
                # 時間制限つきの段階は、制限時間に達するまで終了できない
                row = self._phase_row(conn, p["id"], phase)
                if self._elapsed(row) < limit - TIMEOUT_GRACE_SEC:
                    raise FlowError("質問時間はまだ終了していません")
                reason = "timeout"
                ended_at = self._timeout_end(conn, p["id"], phase, row, limit)
            else:
                reason = "finish_button"
            nxt = self._advance(conn, p, reason, ended_at)
            conn.execute("COMMIT")
            return nxt
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    # ---------- テスト・アンケート ----------

    def submit_test(self, token: str, answers: dict) -> str:
        conn = self.conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            p = self._participant(conn, token)
            name = p["phase"]
            if name not in TEST_PHASES:
                raise FlowError("現在はテストの段階ではありません")
            if not isinstance(answers, dict):
                raise FlowError("回答の形式が不正です", 400)
            items = ordered_test_items(self.test_items, name, p["token"])
            now = db.now_iso()
            rows = []
            for pos, it in enumerate(items, start=1):
                sel = answers.get(it["id"])
                if (not isinstance(sel, list) or not sel
                        or any(not isinstance(i, int) or not 0 <= i < 4 for i in sel)):
                    raise FlowError("すべての問題に1つ以上の選択肢を選んでください", 400)
                sel = sorted(set(sel))
                exact, partial = score_answer(sel, it["correct"])
                rows.append((p["id"], name, it["id"], self.test_items["version"], it["difficulty"], pos,
                             json.dumps(sel), json.dumps(sorted(it["correct"])), int(exact), partial, now))
            conn.executemany(
                """INSERT INTO test_answers (participant_id, test_name, item_id, item_version, difficulty,
                   position, selected, correct, exact, partial, answered_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""", rows,
            )
            nxt = self._advance(conn, p, "complete_button")
            conn.execute("COMMIT")
            return nxt
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def submit_survey(self, token: str, answers: dict) -> str:
        conn = self.conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            p = self._participant(conn, token)
            if p["phase"] != "survey":
                raise FlowError("現在はアンケートの段階ではありません")
            if not isinstance(answers, dict):
                raise FlowError("回答の形式が不正です", 400)
            now = db.now_iso()
            rows = []
            for it in self.survey_items["items"]:
                v = answers.get(it["id"])
                v = "" if v is None else str(v).strip()
                if it["type"] == "likert" and v and v not in {str(i) for i in range(1, len(it["labels"]) + 1)}:
                    raise FlowError(f"「{it['text']}」の回答が不正です", 400)
                if it["type"] == "choice" and v and v not in it["options"]:
                    raise FlowError(f"「{it['text']}」の回答が不正です", 400)
                if it.get("required") and not v:
                    raise FlowError("未回答の項目があります", 400)
                rows.append((p["id"], it["id"], self.survey_items["version"], v[:4000], now))
            conn.executemany(
                "INSERT INTO survey_answers (participant_id, item_id, item_version, value, answered_at) "
                "VALUES (?,?,?,?,?)", rows,
            )
            nxt = self._advance(conn, p, "complete_button")
            conn.execute("COMMIT")
            return nxt
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
