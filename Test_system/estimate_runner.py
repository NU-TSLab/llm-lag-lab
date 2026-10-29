# ▶️ estimate_runner.py
# - 理解度推定を記録していない過去の発話を、後から推定して記録する（管理画面のボタンから。応答には関係しない）
# - 推定はモデルサーバーの /estimate（応答時と同じ方法・過程つき）。1 件ずつ順番に処理する

import threading

import db


class EstimateRunner:
    def __init__(self, exp):
        self.exp = exp
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.state = {"running": False, "total": 0, "done": 0, "errors": 0, "started_at": None,
                      "finished_at": None, "last_error": None, "stopped": False}

    def pending(self, conn, ids: list[int] | None = None) -> list:
        where = f"AND participant_id IN ({','.join('?' * len(ids))})" if ids else ""
        return conn.execute(f"SELECT id, user_text FROM exchanges WHERE status = 'ok' AND comprehension IS NULL {where} "
                            "ORDER BY id", tuple(ids or ())).fetchall()

    def status(self, ids: list[int] | None = None) -> dict:
        conn = self.exp.conn()
        try:
            n = len(self.pending(conn, ids))
        finally:
            conn.close()
        with self._lock:
            return {**self.state, "pending": n}

    def start(self, ids: list[int] | None = None) -> dict:
        with self._lock:
            if self.state["running"]:
                return {**self.state, "already_running": True}
            conn = self.exp.conn()
            try:
                rows = [(r["id"], r["user_text"]) for r in self.pending(conn, ids)]
            finally:
                conn.close()
            self._stop.clear()
            self.state.update(running=True, total=len(rows), done=0, errors=0, started_at=db.now_iso(),
                              finished_at=None, last_error=None, stopped=False)
            self._thread = threading.Thread(target=self._run, args=(rows,), daemon=True)
            self._thread.start()
            return dict(self.state)

    def stop(self) -> dict:
        self._stop.set()
        with self._lock:
            return dict(self.state)

    def _run(self, rows) -> None:
        try:
            for xid, text in rows:
                if self._stop.is_set():
                    with self._lock:
                        self.state["stopped"] = True
                    break
                try:
                    self.exp.record_backfill_estimate(xid, self.exp.model.estimate(text))
                except Exception as e:
                    with self._lock:
                        self.state["errors"] += 1
                        self.state["last_error"] = str(e)
                with self._lock:
                    self.state["done"] += 1
        finally:
            with self._lock:
                self.state.update(running=False, finished_at=db.now_iso())
