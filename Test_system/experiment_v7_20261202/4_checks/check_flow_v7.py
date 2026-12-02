# ▶️ check_flow_v7.py（2026-12-02）：app_v7.py の流れを、偽のモデルサーバーで最初から最後まで通して確かめる
# - 本番の DB・モデルサーバーには触れない（一時フォルダの DB、空いているポートの偽モデルサーバー）
# - 確かめること
#   1. 流れ：intro → guide → chat1（時間切れ）→ test1 → chat2 → test2 → survey → done（v6 と同じ）
#   2. 問題数：テスト1 = 5問（低3・中2）、テスト2 = 15問（低8・中5・高2）。2つのテストで同じ問題が出ない。正解・難易度は参加者に送らない
#   3. 状態の test_counts、参加者画面が static_v7 のスクリプトを読み込むこと
#   4. モデルサーバーへの質問：history は v6 と同じ（その回の発話だけ）。seen_history には chat1 を含むそれまでの全発話と今回の発話が入る
#   5.（2026-12-02b）学籍番号：/api/new は使えない。形式の確かめ、確認してから作る、同じ番号（全角・大文字でも）なら同じチャットに戻る
#   6.（2026-12-02b）各回 3 回以上：1回目は時間切れでも 3 回目の回答まで進まない（その間も質問できる）。2回目は 3 回目まで終了できない
#      画面への can_finish（state と /chat）。1回目の終了時刻は 3 回目の回答の時刻
#   7.（2026-12-02b）削除：時間の記録（client_timings）がある参加者も削除でき、学籍番号も消える（同じ番号で新しく始められる）
# - 使い方（Test_system で）：../rakuten-env/bin/python experiment_v7_20261202/4_checks/check_flow_v7.py
import json
import os
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                 # …/experiment_v7_20261202
TS = os.path.dirname(ROOT)                   # …/Test_system
APP = os.path.join(ROOT, "1_app")
sys.path.insert(0, TS)
sys.path.insert(0, APP)

from flask import Flask, jsonify, request  # noqa: E402
from werkzeug.serving import make_server  # noqa: E402

CALLS = []


def fake_model_server():
    app = Flask("fake_model")

    @app.get("/info")
    def info():
        return jsonify({"server": "fake", "v10": {"version": "fake"}, "v12": {"version": "fake"}, "source_hashes": {}})

    @app.get("/health")
    def health():
        return jsonify({"ok": True})

    @app.post("/query")
    def query():
        body = request.get_json()
        CALLS.append(body)
        last = body["history"][-1]["content"]
        return jsonify({"response": f"[stub] {last}", "comprehension": "中", "vocab_score": 0.0, "sentence_score": 1.0,
                        "specialized_terms": [], "classification_raw": "rule: 中", "retrieved": []})

    srv = make_server("127.0.0.1", 0, app)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class FlowV7(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = fake_model_server()
        cls.tmp = tempfile.mkdtemp(prefix="flow_v7_")
        with open(os.path.join(APP, "config_v7.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        cfg.update(model_server_url=f"http://127.0.0.1:{cls.srv.server_port}", chat1_time_limit_sec=2,
                   db_path=os.path.join(cls.tmp, "experiment.db"))
        path = os.path.join(cls.tmp, "config.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False)
        os.environ["EXP_CONFIG"] = path
        import app_v7
        cls.app = app_v7.create_app()
        cls.app.config["TESTING"] = True
        cls.c = cls.app.test_client()
        cls.exp = cls.app.extensions["experiment"]

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def state(self, t):
        return self.c.get(f"/api/p/{t}/state").get_json()

    def post(self, t, path, body=None):
        return self.c.post(f"/api/p/{t}/{path}", json=body or {})

    def answers(self, t):
        return {it["id"]: [0] for it in self.state(t)["items"]}

    def login(self, sid, create=False):
        return self.c.post("/api/login", json={"student_id": sid, "create": create})

    def chat(self, t, text):
        r = self.post(t, "chat", {"text": text, "timing": {"v": 1, "think_ms": 1000, "type_ms": 500}})
        self.assertEqual(r.status_code, 200, r.get_json())
        return r.get_json()

    def test_flow(self):
        # 5. 学籍番号
        self.assertEqual(self.c.post("/api/new").status_code, 403)  # 新規チャットは使えない
        page = self.c.get("/").get_data(as_text=True)
        self.assertIn("static_v7/participant_v7.js", page)
        self.assertIn("disabled", page.split('id="btn-new"')[1].split(">")[0])
        self.assertEqual(self.login("あ").status_code, 400)
        self.assertEqual(self.login("").status_code, 400)
        r = self.login("CSXX99001").get_json()
        self.assertEqual(r, {"exists": False, "student_id": "csxx99001"})  # 確認の前には作らない
        conn = self.exp.conn()
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM participants").fetchone()[0], 0)
        finally:
            conn.close()
        r = self.login("CSXX99001", create=True).get_json()
        t = r["token"]
        self.assertFalse(r["resumed"])
        r2 = self.login("ｃｓｘｘ９９００１").get_json()  # 全角・小文字でも同じ番号
        self.assertEqual((r2["token"], r2["resumed"]), (t, True))
        self.assertEqual(self.login("csxx99001", create=True).get_json()["token"], t)  # 作る指定でも同じ人に戻る

        st = self.state(t)
        self.assertEqual(st["phase"], "intro")
        self.assertEqual(st["test_counts"], {"test1": 5, "test2": 15})
        self.assertNotIn("can_finish", st)
        page = self.c.get(f"/c/{t}", follow_redirects=True).get_data(as_text=True)
        self.assertIn("static_v7/participant_v7.js", page)
        self.assertEqual(self.c.get("/static_v7/participant_v7.js").status_code, 200)

        self.assertEqual(self.post(t, "start").status_code, 200)
        self.assertEqual(self.post(t, "begin_chat").status_code, 200)
        self.assertFalse(self.state(t)["can_finish"])
        self.assertFalse(self.chat(t, "質問1")["can_finish"])
        self.assertFalse(self.chat(t, "質問2")["can_finish"])
        # 1回目：history はその回の発話、seen_history も同じ（まだ chat1 だけ）
        self.assertEqual([h["content"] for h in CALLS[-1]["history"]], ["質問1", "[stub] 質問1", "質問2"])
        self.assertEqual([h["content"] for h in CALLS[-1]["seen_history"]], ["質問1", "[stub] 質問1", "質問2"])
        time.sleep(2.1)
        # 6. 時間切れでも 2 回では進まない。終了も断る。質問はできる
        st = self.state(t)
        self.assertEqual((st["phase"], st["can_finish"], st["remaining_sec"]), ("chat1", False, 0.0))
        self.assertEqual(self.post(t, "finish_chat").status_code, 409)
        self.assertEqual(self.state(t)["phase"], "chat1")
        self.assertTrue(self.chat(t, "質問2b")["can_finish"])
        st = self.state(t)  # 3 回目の回答が届いたので、いつもどおり時間切れで進む
        self.assertEqual(st["phase"], "test1")
        conn = self.exp.conn()
        try:
            ph = conn.execute("SELECT p.end_reason, p.ended_at, (SELECT MAX(assistant_at) FROM exchanges e WHERE e.participant_id = p.participant_id "
                              "AND e.phase = 'chat1') AS last FROM phases p WHERE p.name = 'chat1'").fetchone()
        finally:
            conn.close()
        self.assertEqual(ph["end_reason"], "timeout")
        self.assertEqual(ph["ended_at"], ph["last"])  # 終了時刻 = 3 回目の回答の時刻
        items1 = st["items"]
        self.assertEqual(len(items1), 5)
        self.assertTrue(all(set(it) == {"id", "question", "options"} for it in items1))  # 正解・難易度を送らない
        self.assertEqual(self.post(t, "test", {"answers": self.answers(t)}).status_code, 200)

        st = self.state(t)
        self.assertEqual((st["phase"], st["can_finish"]), ("chat2", False))
        self.chat(t, "質問3")
        # 2回目：LLM に渡す履歴は 2回目だけ。推定用の seen_history には 1回目の発話も入る
        self.assertEqual([h["content"] for h in CALLS[-1]["history"]], ["質問3"])
        self.assertEqual([h["content"] for h in CALLS[-1]["seen_history"]],
                         ["質問1", "[stub] 質問1", "質問2", "[stub] 質問2", "質問2b", "[stub] 質問2b", "質問3"])
        self.assertFalse(self.chat(t, "質問4")["can_finish"])
        self.assertEqual(self.post(t, "finish_chat").status_code, 409)  # 6. 2 回では終われない
        self.assertTrue(self.chat(t, "質問5")["can_finish"])
        self.assertTrue(self.state(t)["can_finish"])
        self.assertEqual(self.post(t, "finish_chat").status_code, 200)

        st = self.state(t)
        self.assertEqual(st["phase"], "test2")
        items2 = st["items"]
        self.assertEqual(len(items2), 15)
        self.assertFalse({it["id"] for it in items1} & {it["id"] for it in items2})
        self.assertEqual(self.post(t, "test", {"answers": self.answers(t)}).status_code, 200)

        survey = {it["id"]: ("3" if it["type"] == "likert" else (it.get("options") or ["x"])[0])
                  for it in self.exp.survey_items["items"]}
        self.assertEqual(self.post(t, "survey", {"answers": survey}).status_code, 200)
        self.assertEqual(self.state(t)["phase"], "done")
        self.assertEqual(self.login("csxx99001").get_json()["token"], t)  # 終わった人は同じチャット（終了の画面）に戻る

        conn = self.exp.conn()
        try:
            rows = conn.execute("SELECT test_name, difficulty, COUNT(*) AS n FROM test_answers GROUP BY test_name, difficulty").fetchall()
            version = conn.execute("SELECT DISTINCT item_version FROM test_answers").fetchall()
            p = conn.execute("SELECT id, code, note FROM participants WHERE token = ?", (t,)).fetchone()
            n_timing = conn.execute("SELECT COUNT(*) FROM client_timings WHERE participant_id = ?", (p["id"],)).fetchone()[0]
        finally:
            conn.close()
        got = {(r["test_name"], r["difficulty"]): r["n"] for r in rows}
        self.assertEqual(got, {("test1", "低"): 3, ("test1", "中"): 2, ("test2", "低"): 8, ("test2", "中"): 5, ("test2", "高"): 2})
        self.assertEqual([v[0] for v in version], ["traffic-v7.1"])
        self.assertEqual(p["note"], "学籍番号: csxx99001")

        # 7. 削除：時間の記録がある参加者も消せる。学籍番号も消え、同じ番号で新しく始められる
        self.assertEqual(n_timing, 6)
        with self.assertRaises(Exception):
            self.exp.delete_participant(p["id"], "WRONG")
        conn = self.exp.conn()
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM client_timings WHERE participant_id = ?", (p["id"],)).fetchone()[0], 6)
        finally:
            conn.close()
        self.exp.delete_participant(p["id"], p["code"])
        r = self.login("csxx99001").get_json()
        self.assertEqual(r["exists"], False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
