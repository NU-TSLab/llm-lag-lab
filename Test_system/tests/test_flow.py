# 実験フローの自動テスト（一時 DB と、テスト専用のスタブモデルを使う）
# 実行: python -m unittest discover -s tests   （Test_system ディレクトリで）

import json
import os
import shutil
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import db  # noqa: E402
from app import create_app, load_config  # noqa: E402
from items import DIFFICULTIES, ordered_test_items  # noqa: E402
from model_client import ModelError  # noqa: E402


def stub_trace(text, level):
    """推定の過程（estimation_trace.py と同じ形）"""
    return {
        "version": "stub", "method": "main_level_2", "input": text, "duration_sec": 0.1,
        "sentence": {"score": 2.0, "top_k": 2, "formula": "(2 + 2) / 2 = 2.00",
                     "neighbors": [{"rank": 1, "id": 1, "text": "例文A", "difficulty": 2, "distance": 0.5},
                                   {"rank": 2, "id": 2, "text": "例文B", "difficulty": 2, "distance": 0.6}]},
        "extraction": {"terms": ["閉そく"], "method": "名詞", "entities": [], "noun_chunks": [], "noun_tokens": ["閉そく"], "tokens": []},
        "specialized": {"score": 2.5, "exact_hits": 1, "low_robust_applied": False, "weight_formula": "w",
                        "formula": "2.5", "mean_terms": [],
                        "terms": [{"term": "閉そく", "clean": "閉そく", "result": "exact", "matched": "閉そく",
                                   "freq_level": 3, "value": 3, "note": "完全一致"}]},
        "classification": {"prompt": "p", "raw": f"理解度: {level}", "result": level, "parsed": True,
                           "reference": {"threshold_rule": "高", "threshold_detail": "t", "weighted_value": 2.2,
                                         "weighted_rule": "高", "weighted_detail": "w"}},
    }


class StubModel:
    """テスト専用。受け取った条件と履歴を記録し、固定の応答を返す"""

    def __init__(self):
        self.calls = []
        self.fail_next = False

    def query(self, history, condition):
        self.calls.append({"history": history, "condition": condition})
        if self.fail_next:
            self.fail_next = False
            raise ModelError("stub failure")
        return {
            "response": f"[stub] {history[-1]['content']}",
            # 実際のモデルサーバーと同じく、推定は両条件で行う（反映するのはありのみ）
            "comprehension": "中",
            "vocab_score": 2.5,
            "sentence_score": 2.1,
            "comprehension_used_in_response": condition == "with",
            "clarified_query": history[-1]["content"],
            "state_summary": "stub",
            # 「鉄道」を含む質問だけ、しきい値以上の資料が見つかる
            "retrieved": ([{"title": "論文A", "pdf_name": "a.pdf", "similarity": 0.72, "used": True},
                           {"title": "論文A", "pdf_name": "a.pdf", "similarity": 0.65, "used": True},
                           {"title": "論文B", "pdf_name": "b.pdf", "similarity": 0.55, "used": False}]
                          if "鉄道" in history[-1]["content"] else
                          [{"title": "論文B", "pdf_name": "b.pdf", "similarity": 0.41, "used": False}]),
            "timings_sec": {"total": 0.0},
            "condition": condition,
            "estimation_trace": stub_trace(history[-1]["content"], "中"),
        }

    def info(self):
        return {"server": "stub"}

    def estimate(self, text):
        return {"comprehension": "低", "sentence_score": 1.2, "vocab_score": 0.0, "specialized_terms": [],
                "classification_raw": "理解度: 低", "trace": stub_trace(text, "低")}

    def analyze_turn(self, user_text, prev_assistant, assistant_text):
        """「とは」を含む発話は用語の聞き返し、直前の応答がなければ新しい質問、それ以外は掘り下げ。「分析失敗」はエラー"""
        self.calls.append({"analyze_turn": user_text, "prev": prev_assistant})
        if "分析失敗" in user_text:
            raise ModelError("stub analyze failure")
        tt = "new" if not prev_assistant else ("term" if "とは" in user_text else "deepen")
        return {"turn_type": tt, "turn_type_raw": tt, "analyzer": {"version": "stub"},
                "response_difficulty": {"sentence_score": 2.0, "vocab_score": 1.0, "weighted": 1.6, "level": "中",
                                        "trace": {"version": "stub"}}}

    def ragcheck(self, payload):
        """「天気」は正解なし、「失敗」はエラー、それ以外は指標を返す"""
        self.calls.append({"ragcheck": payload})
        q = payload["question"]
        if "失敗" in q:
            raise ModelError("stub ragcheck failure")
        if "天気" in q:
            return {"status": "no_reference", "gt_answer": "資料に該当する情報はありません", "gt_papers": [],
                    "contexts": [], "context_source": "logged", "metrics": {}, "evaluator": {"model": "stub"}}
        v = 0.8 if "鉄道" in q else 0.4
        return {"status": "ok", "gt_answer": f"参照:{q}", "gt_papers": [{"metadata_id": 1, "title": "論文A", "max_similarity": 0.7}],
                "contexts": [{"doc_id": 1}], "context_source": "logged",
                "metrics": {"faithfulness": v, "hallucination": 1 - v, "precision": v, "recall": v, "f1": v,
                            "claim_recall": v, "context_precision": v},
                "extra_metrics": {"context_utilization": v}, "details": {"response_claims": [["a", "b", "c"]], "gt_answer_claims": []},
                "evaluator": {"model": "stub", "gt_prompt_version": "gt-test"}, "duration_sec": 0.1}


class FlowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        cfg = load_config()
        cfg["db_path"] = os.path.join(self.tmp, "test.db")  # 絶対パスなので BASE_DIR と結合されても一時領域
        cfg["chat1_time_limit_sec"] = 2
        self.cfg = cfg
        self.model = StubModel()
        self.app = create_app(cfg, model_client=self.model, admin_password="pw")
        self.app.config["TESTING"] = True
        self.c = self.app.test_client()
        self.exp = self.app.extensions["experiment"]

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def new_participant(self):
        r = self.c.post("/api/new")
        self.assertEqual(r.status_code, 200)
        return r.get_json()["token"]

    def state(self, t):
        return self.c.get(f"/api/p/{t}/state").get_json()

    def post(self, t, path, body=None):
        return self.c.post(f"/api/p/{t}/{path}", json=body or {})

    def answers(self, t, name, correct=True):
        items = ordered_test_items(self.exp.test_items, name, t)  # 参加者ごとに割り当てられた問題
        return {it["id"]: (it["correct"] if correct else [i for i in range(4) if i not in it["correct"]]) for it in items}

    def test_pool_selection(self):
        """出題プール: 1回9問（各難易度3問）、test1 と test2 で重ならない、参加者ごとに異なり、同じ参加者では毎回同じ"""
        ti = self.exp.test_items
        self.assertIn("pool", ti)
        pool = {it["id"]: it for it in ti["pool"]}
        selections = set()
        for _ in range(8):
            t = self.new_participant()
            self.assertEqual(self.state(t)["test_count"], 9)
            got = {}
            for name in ("test1", "test2"):
                items = ordered_test_items(ti, name, t)
                self.assertEqual(len(items), 9)
                self.assertEqual({d: sum(it["difficulty"] == d for it in items) for d in DIFFICULTIES},
                                 {"低": 3, "中": 3, "高": 3})
                self.assertTrue(all(it["id"] in pool for it in items))
                self.assertEqual([it["id"] for it in items], [it["id"] for it in ordered_test_items(ti, name, t)])
                got[name] = {it["id"] for it in items}
            self.assertFalse(got["test1"] & got["test2"])  # 2回のテストで同じ問題を使わない
            selections.add(frozenset(got["test1"]))
        self.assertGreater(len(selections), 1)  # 参加者ごとにランダム

    def test_all_item_files_load(self):
        """切り替え先として残してある問題ファイル（前の版・新しい版・サンプル）がすべて読み込める"""
        import glob
        from items import load_test_items, test_count
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        paths = sorted(glob.glob(os.path.join(base, "items", "test_items*.json")))
        self.assertGreaterEqual(len(paths), 3)
        versions = set()
        for path in paths:
            ti = load_test_items(path)
            versions.add(ti["version"])
            if "pool" in ti:
                self.assertEqual(test_count(ti), 9)
        self.assertEqual(len(versions), len(paths))  # 版の名前が重ならない（記録の item_version で区別できる）

    def test_survey_hides_dummy_flag(self):
        """アンケートの画面には source・dummy を送らない（ダミー項目を見分けられないようにする）"""
        t = self.new_participant()
        conn = self.exp.conn()
        conn.execute("UPDATE participants SET phase = 'survey' WHERE token = ?", (t,))
        conn.close()
        items = self.state(t)["items"]
        self.assertEqual([it["id"] for it in items], [it["id"] for it in self.exp.survey_items["items"]])
        self.assertTrue(any(it.get("dummy") for it in self.exp.survey_items["items"]))
        text = json.dumps(items, ensure_ascii=False)
        for word in ("dummy", "source", "ダミー"):
            self.assertNotIn(word, text)

    def test_full_flow(self):
        t = self.new_participant()
        st = self.state(t)
        self.assertEqual(st["phase"], "intro")
        self.assertNotIn("condition", json.dumps(st))  # 参加者に条件を見せない

        self.assertEqual(self.post(t, "start").status_code, 200)
        # 説明（guide）の段階：まだ質問できず、時間も計らない。「質問を始める」で chat1 へ
        st = self.state(t)
        self.assertEqual(st["phase"], "guide")
        self.assertEqual(self.post(t, "chat", {"text": "説明中の質問"}).status_code, 409)
        self.assertEqual(self.post(t, "start").status_code, 409)  # 二重に開始できない
        self.assertEqual(self.post(t, "begin_chat").status_code, 200)
        self.assertEqual(self.post(t, "begin_chat").status_code, 409)  # 二重に進めない
        self.assertEqual(self.state(t)["phase"], "chat1")
        r = self.post(t, "chat", {"text": "ペロブスカイトとは？"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(set(r.get_json()), {"response"})  # 推定結果を返さない

        # 制限時間前は終了できない
        self.assertEqual(self.post(t, "finish_chat").status_code, 409)
        time.sleep(2.1)
        self.assertEqual(self.post(t, "chat", {"text": "時間切れ後"}).status_code, 409)
        self.assertEqual(self.state(t)["phase"], "test1")  # 状態取得で時間切れ処理

        # 未回答があると提出できない
        partial = self.answers(t, "test1")
        partial.pop(next(iter(partial)))
        self.assertEqual(self.post(t, "test", {"answers": partial}).status_code, 400)
        self.assertEqual(self.post(t, "test", {"answers": self.answers(t, "test1")}).status_code, 200)

        st = self.state(t)
        self.assertEqual(st["phase"], "chat2")
        self.assertIsNone(st["time_limit_sec"])
        self.assertEqual(st["messages"], [])  # 2回目は新しい会話
        self.post(t, "chat", {"text": "質問A"})
        self.post(t, "chat", {"text": "質問B"})
        # 2回目の履歴に1回目は含まれない（carry_history_to_chat2 = false）
        self.assertEqual([h["content"] for h in self.model.calls[-1]["history"]],
                         ["質問A", "[stub] 質問A", "質問B"])
        self.assertEqual(self.post(t, "finish_chat").status_code, 200)

        self.assertEqual(self.post(t, "test", {"answers": self.answers(t, "test2", correct=False)}).status_code, 200)
        survey = {it["id"]: ("3" if it["type"] == "likert" else it.get("options", ["x"])[0]) for it in self.exp.survey_items["items"]}
        self.assertEqual(self.post(t, "survey", {"answers": survey}).status_code, 200)
        self.assertEqual(self.state(t)["phase"], "done")
        # 二重提出は拒否
        self.assertEqual(self.post(t, "survey", {"answers": survey}).status_code, 409)

        # 管理者側の集計
        self.c.post("/admin/login", data={"password": "pw"})
        ov = self.c.get("/api/admin/overview").get_json()
        pid = ov["participants"][0]["id"]
        d = self.c.get(f"/api/admin/participants/{pid}").get_json()
        m = d["metrics"]
        self.assertEqual((m["chat1_turns"], m["chat2_turns"]), (1, 2))
        self.assertEqual(m["test1_exact"], 9)
        self.assertEqual(m["test2_exact"], 0)
        self.assertEqual(d["chats"]["chat1"]["end_reason"], "timeout")
        self.assertEqual(d["chats"]["chat2"]["end_reason"], "finish_button")
        self.assertGreaterEqual(m["chat1_duration_sec"], 2.0)
        # 推定値は両条件で記録される。なし条件は「応答に反映していない」と記録される
        self.assertEqual(len(d["chats"]["chat2"]["comprehension_series"]), 2)
        applied = {e["comprehension_applied"] for e in d["chats"]["chat2"]["exchanges"]}
        self.assertEqual(applied, {d["condition"] == "with"})
        self.assertEqual(self.model.calls[0]["condition"], d["condition"])
        csv = self.c.get(f"/api/admin/export/metrics.csv?ids={pid}")
        self.assertEqual(csv.status_code, 200)
        self.assertIn("chat1_turns", csv.get_data(as_text=True))

    def _conds_of(self, n):
        out = []
        for _ in range(n):
            t = self.new_participant()
            conn = self.exp.conn()
            out.append(conn.execute("SELECT condition FROM participants WHERE token = ?", (t,)).fetchone()[0])
            conn.close()
        return out

    def test_alternate_allocation(self):
        # 既定は交互：あり → なし → あり → …
        self.assertEqual(self.cfg["allocation_method"], "alternate")
        self.assertEqual(self._conds_of(6), ["with", "without"] * 3)
        # 動作確認用の参加者は交互の順番に影響しない
        self.c.post("/admin/login", data={"password": "pw"})
        self.c.post("/api/admin/participants", json={"is_test": True, "condition": "with"})
        self.assertEqual(self._conds_of(2), ["with", "without"])
        # 削除で人数がずれたら、少ない方の条件から埋め直す
        ps = {p["code"]: p for p in self.c.get("/api/admin/overview").get_json()["participants"]}
        for code in ("P002", "P004"):  # なし を2人削除
            self.c.delete(f"/api/admin/participants/{ps[code]['id']}", json={"confirm_code": code})
        self.assertEqual(self._conds_of(3), ["without", "without", "with"])

    def test_block_allocation_balanced(self):
        self.exp.cfg["allocation_method"] = "permuted_block"
        conds = []
        for _ in range(8):
            t = self.new_participant()
            conn = self.exp.conn()
            conds.append(conn.execute("SELECT condition FROM participants WHERE token = ?", (t,)).fetchone()[0])
            conn.close()
        for i in range(0, 8, 4):
            self.assertEqual(sorted(conds[i:i + 4]), ["with", "with", "without", "without"])

    def test_model_error_is_logged_and_retryable(self):
        t = self.new_participant()
        self.post(t, "start")
        self.post(t, "begin_chat")
        self.model.fail_next = True
        r = self.post(t, "chat", {"text": "失敗する質問"})
        self.assertEqual(r.status_code, 502)
        self.assertEqual(self.post(t, "chat", {"text": "再送"}).status_code, 200)
        conn = self.exp.conn()
        rows = conn.execute("SELECT status FROM exchanges ORDER BY id").fetchall()
        ev = conn.execute("SELECT COUNT(*) FROM events WHERE type = 'model_error'").fetchone()[0]
        conn.close()
        self.assertEqual([r[0] for r in rows], ["error", "ok"])
        self.assertEqual(ev, 1)
        # 失敗した発話はモデルへの履歴に含めない
        self.assertEqual([h["content"] for h in self.model.calls[-1]["history"]], ["再送"])

    def test_admin_requires_login_and_test_participant(self):
        self.assertEqual(self.c.get("/api/admin/overview").status_code, 401)
        self.c.post("/admin/login", data={"password": "wrong"})
        self.assertEqual(self.c.get("/api/admin/overview").status_code, 401)
        self.c.post("/admin/login", data={"password": "pw"})
        r = self.c.post("/api/admin/participants", json={"is_test": True, "condition": "without"}).get_json()
        self.assertTrue(r["code"].startswith("T"))
        conn = self.exp.conn()
        used = conn.execute("SELECT COUNT(*) FROM allocation WHERE participant_id IS NOT NULL").fetchone()[0]
        conn.close()
        self.assertEqual(used, 0)  # 動作確認用は割り付け系列を消費しない

    def test_new_chat_always_creates_new_participant(self):
        # 1人目を最後まで終えたあと、同じブラウザで「新規チャット」を押しても続きにならない
        t1 = self.new_participant()
        self.assertEqual(self.c.get(f"/c/{t1}").status_code, 200)
        t2 = self.new_participant()
        self.assertNotEqual(t1, t2)
        self.assertEqual(self.state(t2)["phase"], "intro")
        self.assertEqual(self.c.get("/").status_code, 200)
        self.assertEqual(self.c.get(f"/p/{t1}").status_code, 302)  # 旧 URL は新 URL へ
        r = self.c.post("/api/sessions", json={"tokens": [t1, t2, "unknown"]}).get_json()
        self.assertEqual(sorted(s["token"] for s in r["sessions"]), sorted([t1, t2]))

    def test_test_order_random_per_participant_and_hidden_difficulty(self):
        orders = set()
        for _ in range(4):
            t = self.new_participant()
            self.post(t, "start")
            self.post(t, "begin_chat")
            conn = self.exp.conn()
            conn.execute("UPDATE phases SET started_at = '2000-01-01T00:00:00.000+00:00' WHERE name = 'chat1'")
            conn.close()
            st = self.state(t)  # 時間切れで test1 へ
            self.assertEqual(st["phase"], "test1")
            ids = [it["id"] for it in st["items"]]
            self.assertEqual(ids, [it["id"] for it in self.state(t)["items"]])  # 再読み込みで同じ順
            orders.add(tuple(ids))
            self.assertNotIn("difficulty", json.dumps(st["items"]))
            self.assertNotIn("難易度", json.dumps(st["items"], ensure_ascii=False))
            self.post(t, "test", {"answers": self.answers(t, "test1")})
            conn = self.exp.conn()
            pos = [r[0] for r in conn.execute(
                "SELECT item_id FROM test_answers WHERE participant_id = (SELECT id FROM participants WHERE token = ?) "
                "ORDER BY position", (t,)).fetchall()]
            conn.close()
            self.assertEqual(pos, ids)  # 表示順が記録されている
        self.assertGreater(len(orders), 1)

    def test_rename_chat(self):
        t = self.new_participant()
        self.post(t, "start")
        self.post(t, "begin_chat")
        r = self.post(t, "rename", {"name": "  ペロブスカイト\n の質問  "})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["display_name"], "ペロブスカイト の質問")  # 改行・余分な空白はまとめる
        st = self.state(t)
        self.assertEqual(st["display_name"], "ペロブスカイト の質問")
        self.assertEqual(st["phase"], "chat1")  # 名前変更は段階に影響しない
        s = self.c.post("/api/sessions", json={"tokens": [t]}).get_json()["sessions"][0]
        self.assertEqual(s["display_name"], "ペロブスカイト の質問")
        self.assertEqual(self.post(t, "rename", {"name": "あ" * 51}).status_code, 400)
        self.assertEqual(self.post(t, "rename", {"name": ""}).get_json()["display_name"], "")  # 既定名に戻す
        self.assertEqual(self.c.post("/api/p/unknown/rename", json={"name": "x"}).status_code, 404)
        conn = self.exp.conn()
        n = conn.execute("SELECT COUNT(*) FROM events WHERE type = 'rename'").fetchone()[0]
        conn.close()
        self.assertEqual(n, 2)

    def _admin(self):
        self.c.post("/admin/login", data={"password": "pw"})
        return {p["code"]: p for p in self.c.get("/api/admin/overview").get_json()["participants"]}

    def _run_through(self, t, chat2_questions, correct):
        """1人分を最後まで進める（1回目は開始時刻を過去にして時間切れにする）"""
        self.post(t, "start")
        self.post(t, "begin_chat")
        self.post(t, "chat", {"text": "最初の質問"})
        conn = self.exp.conn()
        conn.execute("UPDATE phases SET started_at = '2000-01-01T00:00:00.000+00:00' "
                     "WHERE name = 'chat1' AND participant_id = (SELECT id FROM participants WHERE token = ?)", (t,))
        conn.close()
        self.assertEqual(self.state(t)["phase"], "test1")
        self.post(t, "test", {"answers": self.answers(t, "test1", correct=correct)})
        for i in range(chat2_questions):
            self.post(t, "chat", {"text": f"追加の質問{i}"})
        self.post(t, "finish_chat")
        self.post(t, "test", {"answers": self.answers(t, "test2", correct=correct)})
        survey = {it["id"]: ("4" if it["type"] == "likert" else it.get("options", ["x"])[0])
                  for it in self.exp.survey_items["items"]}
        self.assertEqual(self.post(t, "survey", {"answers": survey}).status_code, 200)

    def test_analysis_endpoint(self):
        tokens = [self.new_participant() for _ in range(4)]  # 1ブロック＝あり2人・なし2人
        for i, t in enumerate(tokens):
            self._run_through(t, chat2_questions=i + 1, correct=(i % 2 == 0))
        ps = self._admin()
        test_p = self.c.post("/api/admin/participants", json={"is_test": True, "condition": "with"}).get_json()
        self.c.post(f"/api/admin/participants/{ps['P004']['id']}/exclude", json={"excluded": True})
        r = self.c.get("/api/admin/analysis").get_json()
        self.assertEqual(r["scope"], "all")
        self.assertNotIn(test_p["code"], r["included"])  # 動作確認用は既定の対象外
        self.assertEqual(r["excluded"], [])              # 除外中は既定の対象にそもそも入れない
        self.assertEqual(sorted(r["included"]), ["P001", "P002", "P003"])
        a = r["analysis"]
        self.assertEqual(a["groups"]["with"]["n"] + a["groups"]["without"]["n"], 3)
        m = {x["key"]: x for x in a["metrics"]}
        turns = sorted(v["value"] for c in ("with", "without") for v in m["chat2_turns"]["values"][c])
        self.assertEqual(turns, [1, 2, 3])
        self.assertTrue(all(v["value"] >= 0 for c in ("with", "without") for v in m["chat2_duration_min"]["values"][c]))
        # 難易度別：テスト1・2 合計の問題数は 3人 × 18問
        tot = sum(row[c]["total"] for row in a["test_difficulty"] if row["test"] == "all" for c in ("with", "without"))
        self.assertEqual(tot, 54)
        # 理解度推移は推定ありの参加者だけ
        for c in ("with", "without"):  # 理解度推移は両条件とも集計される
            self.assertEqual(len(a["comprehension"]["chat2"][c]["individual"]), a["groups"][c]["n"])
            self.assertEqual(sum(a["comprehension"]["chat2"][c]["levels"].values()),
                             sum(len(i["points"]) for i in a["comprehension"]["chat2"][c]["individual"]))
        # アンケートの分布は回答人数と一致
        s = a["survey"][0]
        self.assertEqual(sum(s["with"]["dist"]) + sum(s["without"]["dist"]), 3)
        # 選択した参加者だけ（除外中を含めて選んでも集計からは外す）
        ids = f"{ps['P001']['id']},{ps['P004']['id']}"
        r2 = self.c.get(f"/api/admin/analysis?ids={ids}").get_json()
        self.assertEqual((r2["scope"], r2["included"], r2["excluded"]), ("selected", ["P001"], ["P004"]))

    def test_timeout_records_deadline_not_revisit_time(self):
        # 1回目の途中で画面を閉じ、1時間後に開き直した場合
        t = self.new_participant()
        self.post(t, "start")
        self.post(t, "begin_chat")
        self.post(t, "chat", {"text": "質問"})
        conn = self.exp.conn()
        conn.execute("UPDATE phases SET started_at = strftime('%Y-%m-%dT%H:%M:%S.000+00:00', 'now', '-3600 seconds') "
                     "WHERE name = 'chat1'")
        conn.execute("UPDATE exchanges SET assistant_at = strftime('%Y-%m-%dT%H:%M:%S.000+00:00', 'now', '-3599 seconds')")
        conn.close()
        self.assertEqual(self.state(t)["phase"], "test1")
        ps = self._admin()
        d = self.c.get(f"/api/admin/participants/{ps['P001']['id']}").get_json()
        # 記録されるのは制限時間（テストでは2秒）で、開き直すまでの1時間ではない
        self.assertAlmostEqual(d["metrics"]["chat1_duration_sec"], 2.0, delta=1.0)
        self.assertEqual(d["chats"]["chat1"]["end_reason"], "timeout")

    def test_rag_evaluation(self):
        t1, t2 = self.new_participant(), self.new_participant()  # 交互なので P001=あり、P002=なし
        for t, qs in ((t1, ["鉄道の遅延は？", "それは何？"]), (t2, ["鉄道の信号は？", "鉄道の閉そくは？", "天気は？"])):
            self.post(t, "start")
            self.post(t, "begin_chat")
            for q in qs:
                self.assertEqual(self.post(t, "chat", {"text": q}).status_code, 200)
        self._admin()
        g = self.c.get("/api/admin/rag").get_json()["rag"]
        self.assertEqual(g["threshold"], 0.6)
        self.assertEqual((g["by_condition"]["with"]["questions"], g["by_condition"]["with"]["hits"]), (2, 1))
        self.assertEqual((g["by_condition"]["without"]["questions"], g["by_condition"]["without"]["hits"]), (3, 2))
        self.assertEqual(g["by_condition"]["without"]["hit_rate"], 66.7)
        self.assertEqual(g["by_condition"]["with"]["top_similarity"]["mean"], round((0.72 + 0.41) / 2, 2))
        # 同じ論文の複数箇所は1回と数える → 論文A：あり1回・なし2回、論文Bは使われていない
        self.assertEqual([(p["title"], p["with"], p["without"]) for p in g["papers"]], [("論文A", 1, 2)])
        self.assertEqual(sorted(m["question"] for m in g["misses"]), ["それは何？", "天気は？"])
        self.assertEqual(sum(h["with"] + h["without"] for h in g["histogram"]), 5)
        self.assertEqual(sum(h["with"] + h["without"] for h in g["histogram"] if h["lo"] is not None and h["lo"] >= 0.6), 3)
        rows = self.c.get("/api/admin/export/rag.csv").get_data(as_text=True).lstrip("\ufeff").splitlines()
        self.assertEqual(len(rows), 1 + 3 * 3 + 2 * 1)  # 見出し + ヒットした3問は3候補ずつ・しなかった2問は1候補ずつ

    def test_ragchecker(self):
        t1, t2 = self.new_participant(), self.new_participant()  # P001=あり、P002=なし
        for t, qs in ((t1, ["鉄道の遅延は？", "それは何？"]), (t2, ["鉄道の信号は？", "天気は？", "失敗する質問"])):
            self.post(t, "start")
            self.post(t, "begin_chat")
            for q in qs:
                self.post(t, "chat", {"text": q})
        self._admin()
        self.assertEqual(self.c.get("/api/admin/ragcheck/status").get_json()["pending"], 5)
        self.c.post("/api/admin/ragcheck/run", json={})
        runner = self.app.extensions["ragcheck_runner"]
        runner._thread.join(10)
        st = self.c.get("/api/admin/ragcheck/status").get_json()
        self.assertEqual((st["running"], st["done"], st["errors"], st["pending"]), (False, 5, 1, 1), st["last_error"])  # エラーは未評価に戻る
        # 2つ目の質問には直前の会話が渡される
        sent = [c["ragcheck"] for c in self.model.calls if "ragcheck" in c]
        second = next(p for p in sent if p["question"] == "それは何？")
        self.assertEqual([h["content"] for h in second["history"]], ["鉄道の遅延は？", "[stub] 鉄道の遅延は？"])
        rc = self.c.get("/api/admin/rag").get_json()["rag"]["ragchecker"]
        w, wo = rc["by_condition"]["with"], rc["by_condition"]["without"]
        self.assertEqual((w["ok"], w["no_reference"], w["error"]), (2, 0, 0))
        self.assertEqual((wo["ok"], wo["no_reference"], wo["error"]), (1, 1, 1))
        self.assertEqual(w["faithfulness"]["mean"], 60.0)   # (80 + 40) / 2、% で集計
        self.assertEqual(w["hallucination"]["mean"], 40.0)
        self.assertEqual(wo["f1"]["n"], 1)                  # 正解なし・エラーは指標の集計に入れない
        rows = list(__import__("csv").reader(self.c.get("/api/admin/export/ragchecker.csv").get_data(as_text=True)
                                            .lstrip("\ufeff").splitlines()))
        self.assertEqual(len(rows), 1 + 5)
        head = rows[0]
        for m in ("faithfulness", "hallucination", "precision", "recall", "f1", "claim_recall", "context_precision"):
            self.assertIn(m, head)
        first = dict(zip(head, rows[1]))
        self.assertEqual((first["status"], first["faithfulness"], first["gt_answer"]), ("ok", "0.8", "参照:鉄道の遅延は？"))
        # 参加者を削除すると評価も消える
        ps = self._admin()
        r = self.c.delete(f"/api/admin/participants/{ps['P001']['id']}", json={"confirm_code": "P001"})
        self.assertEqual(r.status_code, 200)
        conn = self.exp.conn()
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM rag_checks WHERE participant_id = ?", (ps["P001"]["id"],)).fetchone()[0], 0)
        conn.close()

    def test_estimation_trace_and_backfill(self):
        t1, t2 = self.new_participant(), self.new_participant()  # P001=あり、P002=なし
        for t in (t1, t2):
            self.post(t, "start")
            self.post(t, "begin_chat")
            self.post(t, "chat", {"text": "閉そくとは？"})
        ps = self._admin()
        # 過程の記録を始める前の発話（推定なし）を再現する
        conn = self.exp.conn()
        conn.execute("""INSERT INTO exchanges (participant_id, phase, user_text, user_sent_at, status, assistant_text)
                        VALUES (?, 'chat1', '古い質問', '2026-10-21T00:00:00+00:00', 'ok', '古い応答')""", (ps["P002"]["id"],))
        conn.close()
        d1 = self.c.get(f"/api/admin/participants/{ps['P001']['id']}").get_json()
        e = d1["chats"]["chat1"]["exchanges"][0]
        self.assertEqual((e["estimation_source"], e["comprehension_applied"]), ("live", True))
        self.assertEqual(e["estimation_trace"]["specialized"]["terms"][0]["result"], "exact")
        self.assertEqual(self.c.get("/api/admin/estimate/status").get_json()["pending"], 1)
        self.c.post("/api/admin/estimate/run", json={})
        self.app.extensions["estimate_runner"]._thread.join(10)
        self.assertEqual(self.c.get("/api/admin/estimate/status").get_json()["pending"], 0)
        d2 = self.c.get(f"/api/admin/participants/{ps['P002']['id']}").get_json()
        old = [x for x in d2["chats"]["chat1"]["exchanges"] if x["user_text"] == "古い質問"][0]
        self.assertEqual((old["comprehension"], old["estimation_source"], old["comprehension_applied"]), ("低", "backfill", False))
        self.assertEqual(old["estimation_method"], "main_level_2")
        # 分析：両条件の水位（なし条件は記録のみ・後から推定した数も分かる）
        a = self.c.get("/api/admin/analysis").get_json()["analysis"]["comprehension_levels"]
        w, wo = a["by_condition"]["with_all"], a["by_condition"]["without_all"]
        self.assertEqual((w["n"], w["applied"], w["levels"]["中"]), (1, 1, 1))
        self.assertEqual((wo["n"], wo["applied"], wo["backfill"], wo["levels"]["低"], wo["levels"]["中"]), (2, 0, 1, 1, 1))
        self.assertEqual(wo["value"]["mean"], 1.5)
        # 推定の過程の CSV：summary 2 + 例文 2 + 語 1 + 判定 3 = 8 行 / 発話
        rows = self.c.get("/api/admin/export/estimation.csv").get_data(as_text=True).lstrip("\ufeff").splitlines()
        self.assertEqual(len(rows), 1 + 8 * 3)

    def test_turn_analysis(self):
        """対話の分析：発話の種類（再質問）・応答の難しさ・人による修正・集計・CSV"""
        t1, t2 = self.new_participant(), self.new_participant()  # P001=あり、P002=なし
        for t in (t1, t2):
            self.post(t, "start")
            self.post(t, "begin_chat")
            self.post(t, "chat", {"text": "交通信号の研究について教えて"})   # 最初 → 新しい質問
            self.post(t, "chat", {"text": "オフセットとは？"})               # → 用語の聞き返し（再質問）
            self.post(t, "chat", {"text": "それはなぜ大事なの？"})           # → 掘り下げ
        self.post(t2, "chat", {"text": "分析失敗"})
        ps = self._admin()
        self.assertEqual(self.c.get("/api/admin/analysis/status").get_json()["pending"], 7)
        self.c.post("/api/admin/analysis/run", json={})
        self.app.extensions["analysis_runner"]._thread.join(10)
        st = self.c.get("/api/admin/analysis/status").get_json()
        self.assertEqual((st["pending"], st["errors"]), (1, 1))  # エラーの発話はもう一度分析の対象になる
        # 直前の応答は同じ段階の1つ前の応答
        prevs = [c["prev"] for c in self.model.calls if "analyze_turn" in c]
        self.assertEqual(prevs[0], None)
        self.assertEqual(prevs[1], "[stub] 交通信号の研究について教えて")
        d1 = self.c.get(f"/api/admin/participants/{ps['P001']['id']}").get_json()
        ex = d1["chats"]["chat1"]["exchanges"]
        self.assertEqual([e["turn_type"] for e in ex], ["new", "term", "deepen"])
        self.assertEqual([e["is_requestion"] for e in ex], [False, True, False])
        self.assertEqual(ex[0]["response_difficulty"]["level"], "中")
        self.assertEqual(ex[0]["user_weighted"], round(0.6 * 2.1 + 0.4 * 2.5, 3))  # StubModel の推定値
        self.assertEqual(d1["metrics"]["chat1_requestion_rate"], 33.3)
        self.assertEqual(d1["metrics"]["mean_mismatch"], round(abs(1.6 - 2.26), 2))
        # 人が直す：掘り下げ → 言い換えの依頼（再質問）。自動の分類は残り、再分析しても上書きされない
        self.assertEqual(self.c.post(f"/api/admin/exchanges/{ex[2]['id']}/turn_type", json={"turn_type": "rephrase"}).status_code, 200)
        self.assertEqual(self.c.post(f"/api/admin/exchanges/{ex[2]['id']}/turn_type", json={"turn_type": "xxx"}).status_code, 400)
        d1 = self.c.get(f"/api/admin/participants/{ps['P001']['id']}").get_json()
        e3 = d1["chats"]["chat1"]["exchanges"][2]
        self.assertEqual((e3["turn_type"], e3["turn_type_auto"], e3["turn_type_source"], e3["is_requestion"]),
                         ("rephrase", "deepen", "manual", True))
        self.assertEqual(d1["metrics"]["chat1_requestion_rate"], 66.7)
        self.exp.record_analysis(ex[2]["id"], ps["P001"]["id"], self.model.analyze_turn("x", "y", "z"))
        e3 = self.c.get(f"/api/admin/participants/{ps['P001']['id']}").get_json()["chats"]["chat1"]["exchanges"][2]
        self.assertEqual(e3["turn_type"], "rephrase")
        self.c.post(f"/api/admin/exchanges/{ex[2]['id']}/turn_type", json={"turn_type": None})  # 自動に戻す
        e3 = self.c.get(f"/api/admin/participants/{ps['P001']['id']}").get_json()["chats"]["chat1"]["exchanges"][2]
        self.assertEqual((e3["turn_type"], e3["turn_type_source"]), ("deepen", "auto"))
        # 分析画面の集計
        ta = self.c.get("/api/admin/analysis").get_json()["analysis"]["turn_analysis"]
        w = ta["by_condition"]["with_chat1"]
        self.assertEqual((w["turns"], w["requestions"], w["counts"]["term"], w["rate"]["mean"]), (3, 1, 1, 33.3))
        self.assertEqual(ta["by_condition"]["without_chat1"]["not_analyzed"], 1)
        self.assertEqual(ta["response_by_level"]["with_中"]["n"], 3)
        self.assertEqual(ta["mismatch"]["with"]["level_agree"]["rate"], 100.0)  # 応答も推定も「中」
        # CSV：分析した発話ごとに1行（エラーの発話も行は出る）
        rows = list(__import__("csv").reader(self.c.get("/api/admin/export/turn_analysis.csv").get_data(as_text=True)
                                              .lstrip("\ufeff").splitlines()))
        self.assertEqual(len(rows), 1 + 7)
        h = rows[0]
        self.assertEqual([r[h.index("turn_type")] for r in rows[1:4]], ["new", "term", "deepen"])
        self.assertEqual([r[h.index("is_requestion")] for r in rows[1:4]], ["0", "1", "0"])

    def test_without_condition_logs_estimate_but_hides_it(self):
        t1, t2 = self.new_participant(), self.new_participant()  # 交互：P001=あり、P002=なし
        for t in (t1, t2):
            self.post(t, "start")
            self.post(t, "begin_chat")
            r = self.post(t, "chat", {"text": "質問"}).get_json()
            self.assertEqual(set(r), {"response"})  # 参加者には応答本文だけ
        self.assertEqual([c["condition"] for c in self.model.calls], ["with", "without"])
        conn = self.exp.conn()
        rows = conn.execute("SELECT p.condition, e.comprehension, e.model_meta FROM exchanges e "
                            "JOIN participants p ON p.id = e.participant_id ORDER BY e.id").fetchall()
        conn.close()
        for cond, comp, meta in rows:
            self.assertEqual(comp, "中")  # なし条件でも推定結果は記録される
            self.assertEqual(json.loads(meta)["comprehension_used_in_response"], cond == "with")
        self._admin()
        csv_text = self.c.get("/api/admin/export/exchanges.csv").get_data(as_text=True)
        self.assertIn("comprehension_applied", csv_text)

    def test_exports(self):
        import csv as _csv, io as _io, zipfile as _zip
        t1, t2 = self.new_participant(), self.new_participant()
        self._run_through(t1, chat2_questions=2, correct=True)
        self.post(t2, "rename", {"name": "途中の人"})
        ps = self._admin()
        for kind in ("metrics", "exchanges", "tests", "survey", "phases", "events"):
            r = self.c.get(f"/api/admin/export/{kind}.csv")
            self.assertEqual(r.status_code, 200, kind)
            self.assertIn(f"{kind}_", r.headers["Content-Disposition"])
            text = r.get_data(as_text=True)
            self.assertTrue(text.startswith("\ufeff"), kind)  # Excel 用の BOM
            rows = list(_csv.reader(_io.StringIO(text.lstrip("\ufeff"))))
            self.assertGreater(len(rows), 1, kind)
        survey = list(_csv.reader(_io.StringIO(self.c.get("/api/admin/export/survey.csv").get_data(as_text=True).lstrip("\ufeff"))))
        self.assertIn("そう思う", [r[-1] for r in survey])  # 5段階の値に文言が付く
        phases = self.c.get("/api/admin/export/phases.csv").get_data(as_text=True)
        self.assertIn("timeout", phases)
        self.assertIn("finish_button", phases)
        # 指定した参加者だけ
        only = self.c.get(f"/api/admin/export/metrics.csv?ids={ps['P002']['id']}").get_data(as_text=True)
        self.assertIn("途中の人", only)
        self.assertNotIn("P001", only)
        # ZIP に一式入る
        z = _zip.ZipFile(_io.BytesIO(self.c.get("/api/admin/export/all.zip").get_data()))
        self.assertEqual(sorted(z.namelist()), sorted(["README.txt", "metrics.csv", "exchanges.csv", "tests.csv",
                                                       "survey.csv", "phases.csv", "events.csv", "rag.csv", "ragchecker.csv", "estimation.csv",
                                                       "turn_analysis.csv"]))
        self.assertEqual(self.c.get("/api/admin/export/unknown.csv").status_code, 404)

    def test_rename_reflected_in_admin(self):
        t1, t2 = self.new_participant(), self.new_participant()
        self.post(t1, "rename", {"name": "鉄道の質問"})
        ps = self._admin()
        p1 = ps["P001"]
        self.assertEqual(p1["display_name"], "鉄道の質問")
        self.assertEqual(ps["P002"]["display_name"], "")
        self.assertEqual(self.c.get(f"/api/admin/participants/{p1['id']}").get_json()["display_name"], "鉄道の質問")
        ids = ",".join(str(p["id"]) for p in ps.values())
        st = self.c.get(f"/api/admin/stats?ids={ids}").get_json()
        self.assertEqual(sorted(st["included"]), ["P002", "鉄道の質問（P001）"])
        self.assertIn("P001,鉄道の質問,", self.c.get(f"/api/admin/export/metrics.csv?ids={ids}").get_data(as_text=True))
        # 参加者が名前を変え直すと、管理者側も次の取得で新しい名前になる
        self.post(t1, "rename", {"name": "交通の質問"})
        self.assertEqual(self._admin()["P001"]["display_name"], "交通の質問")

    def test_screen_marker_hidden_but_distinguishable(self):
        markers = {}
        for _ in range(4):  # 1ブロック分＝あり2人・なし2人
            t = self.new_participant()
            st = self.state(t)
            conn = self.exp.conn()
            cond = conn.execute("SELECT condition FROM participants WHERE token = ?", (t,)).fetchone()[0]
            conn.close()
            markers.setdefault(cond, set()).add(st["marker"])
            text = json.dumps(st, ensure_ascii=False)
            for word in ("with", "without", "condition", "あり", "なし", "推定"):
                self.assertNotIn(word, text)  # 参加者側に条件を示す語は出さない
        self.assertEqual(markers, {"with": {"a"}, "without": {"b"}})

    def test_exclude_participant_from_stats(self):
        t1, t2 = self.new_participant(), self.new_participant()
        ps = self._admin()
        p1 = ps["P001"]
        r = self.c.post(f"/api/admin/participants/{p1['id']}/exclude", json={"excluded": True, "reason": "途中で中断"})
        self.assertEqual(r.status_code, 200)
        ids = ",".join(str(p["id"]) for p in ps.values())
        st = self.c.get(f"/api/admin/stats?ids={ids}").get_json()
        self.assertEqual(st["excluded"], ["P001"])
        self.assertEqual(st["included"], ["P002"])
        d = self.c.get(f"/api/admin/participants/{p1['id']}").get_json()
        self.assertTrue(d["excluded"])
        self.assertEqual(d["exclusion_reason"], "途中で中断")
        self.assertIn("1,途中で中断", self.c.get(f"/api/admin/export/metrics.csv?ids={ids}").get_data(as_text=True))
        self.c.post(f"/api/admin/participants/{p1['id']}/exclude", json={"excluded": False})
        st = self.c.get(f"/api/admin/stats?ids={ids}").get_json()
        self.assertEqual(sorted(st["included"]), ["P001", "P002"])
        self.assertEqual(self.state(t1)["phase"], "intro")  # 参加者の進行には影響しない

    def test_delete_participant(self):
        tokens = [self.new_participant() for _ in range(3)]
        self.post(tokens[1], "start")
        self.post(tokens[1], "chat", {"text": "消える質問"})
        ps = self._admin()
        p2 = ps["P002"]
        conn = self.exp.conn()
        seq, cond = conn.execute("SELECT seq, condition FROM allocation WHERE participant_id = ?", (p2["id"],)).fetchone()
        conn.close()
        # 確認の番号が違えば削除しない
        self.assertEqual(self.c.delete(f"/api/admin/participants/{p2['id']}", json={"confirm_code": "P001"}).status_code, 400)
        r = self.c.delete(f"/api/admin/participants/{p2['id']}", json={"confirm_code": "p002"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["freed_allocation_seq"], seq)
        conn = self.exp.conn()
        for table in ("exchanges", "phases", "test_answers", "survey_answers"):
            self.assertEqual(conn.execute(f"SELECT COUNT(*) FROM {table} WHERE participant_id = ?", (p2["id"],)).fetchone()[0], 0)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM events WHERE type = 'participant_deleted'").fetchone()[0], 1)
        conn.close()
        r404 = self.c.get(f"/c/{tokens[1]}")
        self.assertEqual(r404.status_code, 404)
        # 画面は返し、ブラウザ側の一覧から消せるよう削除されたトークンを渡す
        self.assertIn(f'window.EXP_MISSING = "{tokens[1]}"', r404.get_data(as_text=True))
        self.assertIn("window.EXP_MISSING = null", self.c.get(f"/c/{tokens[0]}").get_data(as_text=True))
        # 一覧の問い合わせには、削除されたチャットは含まれない
        alive = self.c.post("/api/sessions", json={"tokens": tokens}).get_json()["sessions"]
        self.assertEqual(sorted(x["token"] for x in alive), sorted([tokens[0], tokens[2]]))
        # 次の参加者は削除された人と同じ条件で埋め（人数の釣り合い）、番号は再利用しない
        t4 = self.new_participant()
        conn = self.exp.conn()
        code, cond4 = conn.execute("SELECT code, condition FROM participants WHERE token = ?", (t4,)).fetchone()
        conn.close()
        self.assertEqual((code, cond4), ("P004", cond))
        self.assertEqual(self.c.delete("/api/admin/participants/9999", json={"confirm_code": "P009"}).status_code, 404)

    def test_invalid_answers_rejected(self):
        t = self.new_participant()
        self.post(t, "start")
        self.post(t, "begin_chat")
        self.assertEqual(self.post(t, "test", {"answers": {}}).status_code, 409)  # 段階外
        self.assertEqual(self.post(t, "chat", {"text": "   "}).status_code, 400)


if __name__ == "__main__":
    unittest.main()


class PromptTest(unittest.TestCase):
    """応答プロンプト（prompts.py）の規則。LLM は呼ばない"""

    def setUp(self):
        import prompts
        self.p = prompts

    def test_conditions_differ_only_in_adaptation(self):
        p = self.p
        msgs_wo = p.build_messages("without", "Q", [("本文", "論文A")], None, [])
        msgs_w = p.build_messages("with", "Q", [("本文", "論文A")], None, [], level="低", state_summary="初学者")
        self.assertEqual(msgs_wo[0]["content"], p.COMMON_SYSTEM)                  # なし = 共通プロンプトだけ
        self.assertTrue(msgs_w[0]["content"].startswith(p.COMMON_SYSTEM))        # あり = 共通 ＋ 追加
        self.assertIn(p.LEVEL_INSTRUCTIONS["低"], msgs_w[0]["content"])
        self.assertNotIn("理解度", msgs_wo[0]["content"])
        self.assertEqual(msgs_wo[1:], msgs_w[1:])                                 # 資料・質問の渡し方は同じ
        for level in ("低", "中", "高"):
            self.assertIn(p.LEVEL_INSTRUCTIONS[level], p.system_prompt("with", level, ""))

    def test_without_ignores_estimate_even_if_given(self):
        # なし条件では、推定結果を渡されても応答プロンプトに入れない
        p = self.p
        self.assertEqual(p.system_prompt("without", "低", "初学者"), p.COMMON_SYSTEM)

    def test_no_engagement_instructions(self):
        for phrase in ("やりとりを続ける", "次の会話につながる", "話題を投げかけ", "1,2文"):
            self.assertNotIn(phrase, self.p.COMMON_SYSTEM)
        self.assertIn("末尾に、次の質問を促す文", self.p.COMMON_SYSTEM)

    def test_message_contents(self):
        p = self.p
        hist = [{"role": "user", "content": f"q{i}"} if i % 2 == 0 else {"role": "assistant", "content": f"a{i}"}
                for i in range(10)]
        m = p.build_messages("without", "その手法は？", [("本文1", "論文A"), ("本文2", "論文B")], "論文Aの手法は何か", hist)
        self.assertEqual(len(m), 1 + p.HISTORY_TURNS + 1)
        last = m[-1]["content"]
        self.assertIn("［資料1］（出典：論文A）", last)
        self.assertIn("［質問］\nその手法は？", last)          # 答えるのは参加者自身の質問
        self.assertIn("［質問の意図（補足）］\n論文Aの手法は何か", last)
        none = p.build_messages("without", "天気は？", [], "天気は？", [])[-1]["content"]
        self.assertIn("該当する資料は見つかりませんでした", none)
        self.assertNotIn("補足", none)                      # 明確化が同じ文なら付けない

    def test_degenerate_detection(self):
        d = self.p.degenerate_reason
        self.assertIsNone(d("ペロブスカイト太陽電池は光を吸収して電気に変える装置です。軽く作れることが特長です。"))
        self.assertEqual(d("もちまして、ハロゲン化�{ (ハ) す で\n\nハ\n\nハ\n\nハ\n\nハ! 0\n\n(I'm stuck)"), "replacement_char")
        self.assertEqual(d("はい。\nハ\nハ\nハ\nハ"), "repeated_lines")
        self.assertEqual(d("説明説明説明説明説明説明説明説明です。"), "repeated_chars")
        self.assertEqual(d("OK"), "too_short")
        self.assertEqual(d("This answer is written entirely in English text."), "not_japanese")
        self.assertIsNone(d("比較すると次のとおりです。\n| 方式 | 特徴 |\n|---|---|\n| 固定閉そく | 区間ごとに1列車 |"))

    def test_ends_with_question(self):
        q = self.p.ends_with_question
        self.assertTrue(q("…が進められています。どのテーマに特に興味がありますか？"))
        self.assertFalse(q("移動閉そくでは各列車が遅延を吸収しやすくなります。"))
