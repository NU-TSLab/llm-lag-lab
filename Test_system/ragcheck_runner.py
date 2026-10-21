# ▶️ ragcheck_runner.py
# - 管理画面の「RAGChecker で評価」ボタンから、未評価の応答をまとめて評価する（実験アプリ側）
# - 評価そのものはモデルサーバーの /ragcheck が行い、結果をここで rag_checks テーブルに記録する
# - 1 件ずつ順番に処理する（LLM サーバーへの負荷を抑えるため）。途中で止めても、記録済みの分は残る

import json
import threading
import time

import db

METRIC_COLUMNS = ["faithfulness", "hallucination", "precision", "recall", "f1", "claim_recall", "context_precision"]


class RagCheckRunner:
    def __init__(self, exp):
        self.exp = exp
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.state = {"running": False, "total": 0, "done": 0, "errors": 0, "current": None,
                      "started_at": None, "finished_at": None, "last_error": None, "stopped": False}

    def pending(self, conn, ids: list[int] | None = None) -> list:
        """評価していない応答（前回エラーになったものを含む）"""
        where = f"AND e.participant_id IN ({','.join('?' * len(ids))})" if ids else ""
        return conn.execute(
            f"""SELECT e.* FROM exchanges e LEFT JOIN rag_checks r ON r.exchange_id = e.id
                WHERE e.status = 'ok' AND (r.exchange_id IS NULL OR r.status = 'error') {where}
                ORDER BY e.id""", tuple(ids or ())).fetchall()

    def status(self, ids: list[int] | None = None) -> dict:
        conn = self.exp.conn()
        try:
            n_pending = len(self.pending(conn, ids))
        finally:
            conn.close()
        with self._lock:
            return {**self.state, "pending": n_pending}

    def start(self, ids: list[int] | None = None) -> dict:
        with self._lock:
            if self.state["running"]:
                return {**self.state, "already_running": True}
            conn = self.exp.conn()
            try:
                rows = self.pending(conn, ids)
            finally:
                conn.close()
            self._stop.clear()
            self.state.update(running=True, total=len(rows), done=0, errors=0, current=None,
                              started_at=db.now_iso(), finished_at=None, last_error=None, stopped=False)
            self._thread = threading.Thread(target=self._run, args=([r["id"] for r in rows],), daemon=True)
            self._thread.start()
            return dict(self.state)

    def stop(self) -> dict:
        self._stop.set()
        with self._lock:
            return dict(self.state)

    def _history(self, conn, e) -> list[dict]:
        """その応答より前の会話（応答の生成に渡したのと同じ範囲）"""
        phases = ["chat1", "chat2"] if (e["phase"] == "chat2" and self.exp.cfg.get("carry_history_to_chat2")) else [e["phase"]]
        hist = []
        for r in conn.execute(
            f"SELECT user_text, assistant_text FROM exchanges WHERE participant_id = ? AND id < ? "
            f"AND phase IN ({','.join('?' * len(phases))}) AND status = 'ok' ORDER BY id",
            (e["participant_id"], e["id"], *phases)).fetchall():
            hist += [{"role": "user", "content": r["user_text"]}, {"role": "assistant", "content": r["assistant_text"]}]
        return hist

    def evaluate_one(self, exchange_id: int) -> str:
        conn = self.exp.conn()
        try:
            e = conn.execute("SELECT * FROM exchanges WHERE id = ?", (exchange_id,)).fetchone()
            if not e:  # 評価中に参加者が削除された
                return "skipped"
            payload = {"question": e["user_text"], "response": e["assistant_text"],
                       "clarified_query": e["clarified_query"],
                       "retrieved": json.loads(e["retrieved"]) if e["retrieved"] else None,
                       "history": self._history(conn, e)}
        finally:
            conn.close()
        t0 = time.perf_counter()
        try:
            r = self.exp.model.ragcheck(payload)
            error = None
        except Exception as ex:  # モデルサーバーの停止・タイムアウトなど
            r, error = {}, str(ex)
        m = r.get("metrics") or {}
        conn = self.exp.conn()
        try:
            if not conn.execute("SELECT 1 FROM exchanges WHERE id = ?", (exchange_id,)).fetchone():
                return "skipped"
            dumps = lambda v: json.dumps(v, ensure_ascii=False) if v is not None else None
            conn.execute(
                f"""INSERT OR REPLACE INTO rag_checks (exchange_id, participant_id, status, gt_answer, gt_papers,
                    context_source, contexts, {', '.join(METRIC_COLUMNS)}, extra_metrics, details, evaluator,
                    error, duration_sec, evaluated_at)
                    VALUES ({', '.join('?' * (13 + len(METRIC_COLUMNS)))})""",
                (exchange_id, e["participant_id"], "error" if error else r.get("status", "ok"), r.get("gt_answer"),
                 dumps(r.get("gt_papers")), r.get("context_source"), dumps(r.get("contexts")),
                 *[m.get(k) for k in METRIC_COLUMNS], dumps(r.get("extra_metrics")), dumps(r.get("details")),
                 dumps(r.get("evaluator")), error, r.get("duration_sec", round(time.perf_counter() - t0, 2)),
                 db.now_iso()))
        finally:
            conn.close()
        if error:
            raise RuntimeError(error)
        return r.get("status", "ok")

    def _run(self, exchange_ids: list[int]) -> None:
        try:
            for xid in exchange_ids:
                if self._stop.is_set():
                    with self._lock:
                        self.state["stopped"] = True
                    break
                with self._lock:
                    self.state["current"] = xid
                try:
                    self.evaluate_one(xid)
                except Exception as ex:
                    with self._lock:
                        self.state["errors"] += 1
                        self.state["last_error"] = str(ex)
                with self._lock:
                    self.state["done"] += 1
        finally:
            with self._lock:
                self.state.update(running=False, current=None, finished_at=db.now_iso())
