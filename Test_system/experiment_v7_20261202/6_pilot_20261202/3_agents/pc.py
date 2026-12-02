"""模擬参加者（エージェント）用の操作スクリプト（2026-12-02）。参加者画面（static_v7/participant_v7.js）で見えるものだけを出す
- 確認用のアプリ（既定 http://127.0.0.1:5053（5052 は閲覧用サイトが使用中）、app_v7 ＋ model_server_v12 3102）を操作する。本番には触れない
- 使い方：python3 pc.py 学籍番号 コマンド [引数]
    login [yes]   学籍番号の入力（初めての番号は確認が出る → login yes）
    state         今の画面
    start         「はじめに」の「開始」
    begin         「質問のしかた」の「質問を始める」
    chat "質問"   質問を送る（回答が出るまで待つ。数分かかることがある）
    finish        「質問を終了」（画面にボタンがあるときだけ）
    test '{"問題id":[選択肢の番号,...], ...}'   テストの提出（番号は 0〜3。各問題 1 つ以上）
    survey '{"項目id":"1〜5", "選択式の項目id":"選択肢の文", "free_noticed":"..."}'   アンケートの提出
- 画面と同じく、質問の回数の決まり（各回 3 回以上）は出さない。1回目は時間切れでも回数が足りなければ残り時間を出さずに続けられ、
  2回目は回数が足りるまで「質問を終了」のボタンが出ない"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = os.getenv("PILOT_APP_URL", "http://127.0.0.1:5053")
STATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".pc_state")
GUIDE = """質問のしかた
このあと、AI のチャットボットに、交通分野の研究について質問してもらいます。チャットボットは、交通の研究論文の内容をもとに答えます。
こんなことを聞いてみてください
 1. 交通分野では、どんな研究が行われているのか
 2. なぜ、その研究が必要なのか
 3. 研究では、どんな方法が使われているのか
 4. どんな結果が出て、実際に使うと何が変わるのか
どれから聞いてもかまいません。回答に分からない言葉があれば、そのまま「〇〇って何？」と聞き返してください。細かい数字や式を覚える必要はありません。
進め方
 ・1回目の質問は10分です。時間になると、自動でテスト（練習）に進みます。
 ・テストのあとに、2回目の質問があります。時間制限はありません。満足したら、または理解できたと思ったら「質問を終了」を押してください。
 ・回答が出るまで30秒〜1分ほどかかります。インターネットやほかの AI は使わないでください。
［質問を始める］ボタン（begin）"""


def req(path, body=None, timeout=900):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    r = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as res:
            return res.status, json.load(res)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.load(e)
        except Exception:  # noqa: BLE001
            return e.code, {"error": str(e)}


def token_of(sid):
    st, r = req("/api/login", {"student_id": sid, "create": False})
    if st != 200 or not r.get("token"):
        sys.exit("まだ始めていません。python3 pc.py 学籍番号 login で始めてください。" if st == 200 else r.get("error"))
    return r["token"]


def mark(sid, key, value=None):
    os.makedirs(STATE_DIR, exist_ok=True)
    p = os.path.join(STATE_DIR, sid + ".json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    if value is None:
        return d.get(key)
    d[key] = value
    json.dump(d, open(p, "w"))


def fmt(sec):
    sec = max(0, int(sec))
    return f"{sec // 60:02d}:{sec % 60:02d}"


GREETING = {}


def greeting():
    if not GREETING:
        st, g = req("/greeting_v6.json")
        GREETING.update(g if st == 200 else {})
    return GREETING


def show(sid, s):
    ph = s["phase"]
    labels = {"intro": "はじめに", "guide": "質問のしかた", "chat1": "質問（1回目）", "test1": "テスト（1回目）", "chat2": "質問（2回目）",
              "test2": "テスト（2回目）", "survey": "アンケート", "done": "終了"}
    print(f"【画面：{labels[ph]}】")
    tc = s.get("test_counts") or {}
    if ph == "intro":
        print(f"""はじめに
これから次の順番で進みます。
 1. システムに質問する（10分）
 2. テスト（{tc.get('test1')}問。練習です）
 3. もう一度システムに質問する（時間制限なし。満足したら、または理解できたと思ったら「質問を終了」を押してください）
 4. テスト（{tc.get('test2')}問）
 5. アンケート
「開始」を押すと、質問のしかたの説明が表示されます。［開始］ボタン（start）""")
    elif ph == "guide":
        print(GUIDE)
    elif ph in ("chat1", "chat2"):
        limited = s.get("time_limit_sec") is not None
        can = s.get("can_finish", True)
        g = greeting().get(ph)
        if g:
            print("AI：" + g)
        for m in s.get("messages", []):
            who = {"user": "あなた", "assistant": "AI", "error": "（エラー）"}[m["role"]]
            print(f"\n{who}：{m['content']}")
        if not s.get("messages"):
            print("\n（薄い字の案内）" + ("どれから聞いてもかまいません。10分たつと、自動でテストに進みます。" if limited else
                                    ("満足したら、または理解できたと思ったら、右上の「質問を終了」を押してください。" if can else
                                     "分からなかったことや、もっと知りたいことを質問してください。")))
        if limited:
            rem = s.get("remaining_sec") or 0
            print(f"\n［右上］残り {fmt(rem)}" if (rem > 0 or can) else "\n［右上］（表示なし）")
            print("（入力欄の下）Enter で送信、Shift + Enter で改行。時間になると自動でテストに進みます。")
        else:
            print(f"\n［右上］経過 {fmt(s.get('elapsed_sec') or 0)}" + ("　［質問を終了］ボタン（finish）" if can else ""))
            print("（入力欄の下）Enter で送信、Shift + Enter で改行。" + ("満足したら、または理解できたと思ったら右上の「質問を終了」を押してください。" if can else ""))
    elif ph in ("test1", "test2"):
        if ph == "test1":
            print("このテストは練習です。2回目の質問で、どんなことを聞けばよいかの参考にしてください。")
        print("各問題について、正しいと思う選択肢をすべて選んでください（1つ以上）。")
        for i, it in enumerate(s["items"], 1):
            print(f"\n問{i}.（id: {it['id']}）{it['question']}")
            for k, o in enumerate(it["options"]):
                print(f"  {k}: {'ABCD'[k]}. {o}")
        print("\n［完了］（test '{\"問題id\":[番号,...], ...}' で全問まとめて提出）")
    elif ph == "survey":
        print("最後にアンケートにお答えください。")
        for i, it in enumerate(s["items"], 1):
            opt = (" / ".join(f"{k + 1}. {l}" for k, l in enumerate(it["labels"])) if it["type"] == "likert"
                   else (" / ".join(it["options"]) if it["type"] == "choice" else "（自由記述）"))
            print(f"{i}.（id: {it['id']}）{it['text']}{'' if it.get('required') else '（任意）'}\n   {opt}")
    elif ph == "done":
        print("ご協力ありがとうございました\n以上で実験は終了です。")


def state(sid, tok):
    st, s = req(f"/api/p/{tok}/state")
    if st != 200:
        sys.exit(s.get("error"))
    # 画面と同じ：1回目で時間になり、終われる状態なら自動でテストへ（participant_v7.js の onTimeUp）
    if s["phase"] == "chat1" and (s.get("remaining_sec") or 0) <= 0 and s.get("can_finish") and not s.get("pending"):
        req(f"/api/p/{tok}/finish_chat", {})
        print("（お知らせ）質問時間が終了しました。テストに進みます。［OK］\n")
        st, s = req(f"/api/p/{tok}/state")
    return s


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sid, cmd, args = sys.argv[1], sys.argv[2], sys.argv[3:]
    if cmd == "login":
        st, r = req("/api/login", {"student_id": sid, "create": bool(args and args[0] == "yes")})
        if st != 200:
            sys.exit(r.get("error"))
        if r.get("token"):
            print("続きから再開します。" if r.get("resumed") else "始めました。")
            show(sid, state(sid, r["token"]))
        else:
            print(f"学籍番号「{r['student_id']}」で始めます。よろしいですか？ → python3 pc.py {sid} login yes")
        return
    tok = token_of(sid)
    if cmd == "state":
        show(sid, state(sid, tok))
    elif cmd in ("start", "begin"):
        st, r = req(f"/api/p/{tok}/{'start' if cmd == 'start' else 'begin_chat'}", {})
        if st != 200:
            print("エラー：" + r.get("error", ""))
        show(sid, state(sid, tok))
    elif cmd == "chat":
        s = state(sid, tok)
        if s["phase"] not in ("chat1", "chat2"):
            show(sid, s)
            return
        text = " ".join(args).strip()
        last = mark(sid, "last_shown") or time.time()
        timing = {"v": 1, "anchor_kind": "answer", "think_ms": int((time.time() - last) * 1000), "type_ms": 0, "pause_ms": 0,
                  "hidden_ms": 0, "typed_during_wait": False, "inputs": 1, "deletes": 0, "pastes": 0, "text_len": len(text),
                  "client_sent_epoch_ms": int(time.time() * 1000)}
        t0 = time.time()
        st, r = req(f"/api/p/{tok}/chat", {"text": text, "timing": timing})
        wait = time.time() - t0
        mark(sid, "last_shown", time.time())
        if st == 200:
            if r.get("tid") is not None:
                req(f"/api/p/{tok}/timing_shown", {"tid": r["tid"], "ok": True, "client_wait_ms": int(wait * 1000), "hidden_while_waiting_ms": 0})
            print(f"あなた：{text}\n\nAI：{r['response']}\n\n（回答が出るまで {wait:.0f} 秒）")
        else:
            print(f"あなた：{text}\n\n（エラー）{r.get('error')}")
        s = state(sid, tok)
        if s["phase"] in ("chat1", "chat2"):
            if s.get("time_limit_sec") is not None:
                rem = s.get("remaining_sec") or 0
                print(f"［右上］残り {fmt(rem)}" if (rem > 0 or s.get("can_finish")) else "［右上］（表示なし）")
            else:
                print(f"［右上］経過 {fmt(s.get('elapsed_sec') or 0)}" + ("　［質問を終了］ボタン（finish）" if s.get("can_finish") else ""))
        else:
            show(sid, s)
    elif cmd == "finish":
        s = state(sid, tok)
        if s["phase"] != "chat2" or not s.get("can_finish"):
            print("画面にそのボタンはありません。")
            show(sid, s)
            return
        st, r = req(f"/api/p/{tok}/finish_chat", {})
        if st != 200:
            print("エラー：" + r.get("error", ""))
        show(sid, state(sid, tok))
    elif cmd == "test":
        st, r = req(f"/api/p/{tok}/test", {"answers": json.loads(args[0])})
        if st != 200:
            print("エラー：" + r.get("error", ""))
        show(sid, state(sid, tok))
    elif cmd == "survey":
        st, r = req(f"/api/p/{tok}/survey", {"answers": json.loads(args[0])})
        if st != 200:
            print("エラー：" + r.get("error", ""))
        show(sid, state(sid, tok))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
