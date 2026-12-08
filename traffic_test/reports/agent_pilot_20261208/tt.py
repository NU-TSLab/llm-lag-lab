#!/usr/bin/env python3
"""予備実験用の操作コマンド（127.0.0.1:5081 の試験用サイトだけを操作する）
  tt.py ID start left|right   … 開始（left=推定なし, right=推定あり）。説明・デモを通過して本番の Q1 へ
  tt.py ID show               … 今の問題（問題文・選択肢）と、これまでの対話を表示
  tt.py ID chat "質問文"      … 今の問題で対話システムに質問
  tt.py ID answer 2           … 選択式は番号、記述式は文章で回答して次の問題へ
  tt.py ID survey             … アンケートの項目を表示
  tt.py ID survey_submit '{"S01":4,...,"B01":"ない","B02":"持っていない","F01":"..."}'
"""
import json, sys, time, pathlib, urllib.request, urllib.error, http.cookiejar

BASE = "http://127.0.0.1:5081"
DIR = pathlib.Path(__file__).parent / "clients"
DIR.mkdir(exist_ok=True)


def opener(pid):
    jar = http.cookiejar.MozillaCookieJar(str(DIR / f"{pid}.cookies"))
    if (DIR / f"{pid}.cookies").exists():
        jar.load(ignore_discard=True, ignore_expires=True)
    return jar, urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def call(pid, path, body=None):
    jar, op = opener(pid)
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "agent-pilot"},
                                 method="GET" if body is None else "POST")
    try:
        with op.open(req, timeout=400) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:
        out = json.loads(e.read() or b"{}")
        out["_status"] = e.code
    jar.save(ignore_discard=True, ignore_expires=True)
    return out


def meta(pid):
    f = DIR / f"{pid}.json"
    return json.loads(f.read_text()) if f.exists() else {}


def save_meta(pid, m):
    (DIR / f"{pid}.json").write_text(json.dumps(m))


def show(pid):
    s = call(pid, "/api/state")
    if s.get("stage") != "test":
        print("現在の画面:", s.get("stage"), "（test 以外。survey ならアンケートへ）")
        return
    q = s["question"]
    m = meta(pid)
    if m.get("qid") != q["id"]:
        m.update(qid=q["id"], shown=time.time())
        save_meta(pid, m)
        call(pid, "/api/event", {"type": "question_shown", "question_id": q["id"]})
    print(f"=== 問題 {s['index'] + 1} / {s['total']}  [{q['id']}]  形式: {'選択式' if q['type'] == 'choice' else '記述式'}"
          f"  対話システム: {'使える' if q['dialogue_enabled'] else '使えない'}")
    if q.get("conditions"):
        print("条件:", json.dumps(q["conditions"], ensure_ascii=False))
    print(q["text"])
    for i, o in enumerate(q.get("options") or [], 1):
        print(f"  {i}. {o}")
    print(s["instructions"]["with_dialogue" if q["dialogue_enabled"] else "without_dialogue"])
    if s["messages"]:
        print("--- これまでの対話（全問題） ---")
        for x in s["messages"]:
            print(f"[{x['question_id']}] {'あなた' if x['role'] == 'user' else '対話システム'}: {x['content']}")


def main():
    pid, cmd, *rest = sys.argv[1:]
    if cmd == "start":
        side = rest[0]
        print(call(pid, "/api/start", {"participant_id": pid, "start_button": side}))
        print(call(pid, "/api/advance", {"to": "demo"}))
        print(call(pid, "/api/advance", {"to": "test"}))
        show(pid)
    elif cmd == "show":
        show(pid)
    elif cmd == "chat":
        s = call(pid, "/api/state")
        t0 = time.time()
        r = call(pid, "/api/chat", {"question_id": s["question"]["id"], "message": rest[0]})
        if "reply" in r:
            print(f"対話システム（{time.time() - t0:.0f} 秒）:\n{r['reply']}")
        else:
            print("エラー:", r.get("error"), r.get("_status"))
    elif cmd == "answer":
        s = call(pid, "/api/state")
        q = s["question"]
        m = meta(pid)
        el = round(time.time() - m["shown"], 1) if m.get("qid") == q["id"] else None
        ans = int(rest[0]) if q["type"] == "choice" else rest[0]
        r = call(pid, "/api/answer", {"question_id": q["id"], "answer": ans, "elapsed_sec": el})
        print(r)
        if r.get("stage") == "test":
            show(pid)
    elif cmd == "survey":
        s = call(pid, "/api/state")
        print(json.dumps(s.get("survey"), ensure_ascii=False, indent=1))
    elif cmd == "survey_submit":
        print(call(pid, "/api/survey", {"responses": json.loads(rest[0])}))


if __name__ == "__main__":
    main()
