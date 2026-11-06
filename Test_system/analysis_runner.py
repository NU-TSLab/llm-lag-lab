# ▶️ analysis_runner.py
# - 対話の分析（発話の種類・応答の難しさ）を、まだ分析していない発話について後から行う（管理画面のボタンから）
# - 分析はモデルサーバーの /analyze_turn。1 件ずつ順番に処理する（estimate_runner.py と同じ作り）
# - 参加者の応答を遅くしないよう、実験中には実行しないこと

import threading

import db


class AnalysisRunner:
    def __init__(self, exp):
        self.exp = exp
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.state = {"running": False, "total": 0, "done": 0, "errors": 0, "started_at": None,
                      "finished_at": None, "last_error": None, "stopped": False}

    def pending(self, conn, ids: list[int] | None = None) -> list[dict]:
        """分析していない（または前回エラーだった）応答済みの発話。直前の応答（同じ段階の1つ前）も添える"""
        where = f"AND e.participant_id IN ({','.join('?' * len(ids))})" if ids else ""
        rows = conn.execute(f"""
            SELECT e.id, e.participant_id, e.phase, e.user_text, e.assistant_text,
                   (SELECT p.assistant_text FROM exchanges p
                     WHERE p.participant_id = e.participant_id AND p.phase = e.phase AND p.status = 'ok' AND p.id < e.id
                     ORDER BY p.id DESC LIMIT 1) AS prev_assistant
            FROM exchanges e LEFT JOIN exchange_analysis a ON a.exchange_id = e.id
            WHERE e.status = 'ok' AND (a.exchange_id IS NULL OR a.status IN ('error', 'manual')) {where}
            ORDER BY e.id""", tuple(ids or ())).fetchall()
        return [dict(r) for r in rows]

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
                rows = self.pending(conn, ids)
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
            for r in rows:
                if self._stop.is_set():
                    with self._lock:
                        self.state["stopped"] = True
                    break
                try:
                    result = self.exp.model.analyze_turn(r["user_text"], r["prev_assistant"], r["assistant_text"])
                    self.exp.record_analysis(r["id"], r["participant_id"], result)
                except Exception as e:
                    self.exp.record_analysis(r["id"], r["participant_id"], None, error=str(e))
                    with self._lock:
                        self.state["errors"] += 1
                        self.state["last_error"] = str(e)
                with self._lock:
                    self.state["done"] += 1
        finally:
            with self._lock:
                self.state.update(running=False, finished_at=db.now_iso())
