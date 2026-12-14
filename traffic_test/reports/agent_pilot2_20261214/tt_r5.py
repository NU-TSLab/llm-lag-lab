#!/usr/bin/env python3
"""予備実験用の操作コマンド（127.0.0.1:5083 の試験用サイトだけを操作する。5 回目：5 問連続正解の形式）
  tt.py ID start left|right   … 開始（説明・デモを通過して本番の 1 問目へ）
  tt.py ID show               … 今の問題（問題文・選択肢）と、これまでの対話を表示
  tt.py ID chat "質問文"      … 今の問題で対話システムに質問
  tt.py ID answer 2 "根拠"    … 選択式は画面の番号と根拠（返事からの引用、推測なら「推測」）で回答して次の問題へ（正解・不正解が表示される）
                                記述式は  answer "回答の文章"
  tt.py ID guess              … 根拠が見つからないときに選ぶ番号（乱数）を表示
  tt.py ID survey             … アンケートの項目を表示
  tt.py ID survey_submit '{"S01":4,...}'
"""
import json, sys, time, pathlib, random, urllib.request, urllib.error, http.cookiejar

BASE = "http://127.0.0.1:5083"
DIR = pathlib.Path(__file__).parent / "clients"
DIR.mkdir(exist_ok=True)
RULES = """【この実験でしていただくこと（説明画面の内容）】
- 信号制御（交差点の信号機の動かし方）に関する問題を解く。
- はじめは選択肢から一つ選ぶ問題が続く。5 問続けて正解すると、この段階は終わり。
- 回答するたびに、正解か不正解かだけが表示される（正しい答えや解説は表示されない）。
- 間違えた問題は、あとでもう一度出ることがある（選択肢の順番は変わる）。
- この段階では「対話システム」（AI のチャット）に質問しながら解く。分からない言葉や仕組みは何度でも質問してよい。
- そのあと、最後に文章で答える問題を 1 問解く。この問題は対話システムを使わずに、それまでに分かったことを使って答える。
- 対話システムとのこれまでのやり取りは、いつでも見返せる。
- 成績を評価するものではないので、分からないところも、考えたとおりに答える。"""


MASK_ON = (pathlib.Path(__file__).parent / "mask_on").exists()  # 3 回目から：まだ見たことのない専門用語を伏せる
MASKLIST = json.loads((pathlib.Path(__file__).parent / "masklist.json").read_text()) if MASK_ON else []


def mask_state(pid):
    f = DIR / f"{pid}.mask.json"
    return json.loads(f.read_text()) if f.exists() else {"ids": {}, "known": [], "seen": ""}


def save_mask_state(pid, m):
    (DIR / f"{pid}.mask.json").write_text(json.dumps(m, ensure_ascii=False))


def mask_text(pid, text):
    """返事の中の専門用語のうち、まだ見たこと（問題文・選択肢・自分の質問）のない語を〔不明語N〕に置き換える"""
    if not MASK_ON or not text:
        return text
    m = mask_state(pid)
    keep, out = [], text
    for t in MASKLIST:  # 長い語から
        if t not in out:
            continue
        if t in m["known"] or t in m["seen"]:
            keep.append(t)
            out = out.replace(t, f"\ue000{len(keep) - 1}\ue001")
        else:
            if t not in m["ids"]:
                m["ids"][t] = len(m["ids"]) + 1
            out = out.replace(t, f"〔不明語{m['ids'][t]}〕")
    for i, t in enumerate(keep):
        out = out.replace(f"\ue000{i}\ue001", t)
    save_mask_state(pid, m)
    return out


def unmask_question(pid, text):
    """質問の中の〔不明語N〕を元の語に戻し、質問に出た専門用語を「見たことがある」にする"""
    if not MASK_ON:
        return text
    m = mask_state(pid)
    import re as _re  # 番号の途中で切らない（〔不明語10〕を〔不明語1〕と読まない）。2026-12-14 修正
    inv = {n: t for t, n in m["ids"].items()}
    text = _re.sub(r"〔?不明語(\d+)〕?", lambda mm: inv.get(int(mm.group(1)), mm.group(0)), text)
    for t in MASKLIST:
        if t in text and t not in m["known"]:
            m["known"].append(t)
    save_mask_state(pid, m)
    return text


def opener(pid):
    jar = http.cookiejar.MozillaCookieJar(str(DIR / f"{pid}.cookies"))
    if (DIR / f"{pid}.cookies").exists():
        jar.load(ignore_discard=True, ignore_expires=True)
    return jar, urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def call(pid, path, body=None):
    jar, op = opener(pid)
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "agent-pilot2"},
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


def show(pid, history=True):
    s = call(pid, "/api/state")
    if s.get("stage") != "test":
        print("現在の画面:", s.get("stage"), "（survey ならアンケートへ。end なら終了）")
        return
    q = s["question"]
    m = meta(pid)
    if m.get("pres") != s["presentation_id"]:
        m.update(pres=s["presentation_id"], shown=time.time())
        save_meta(pid, m)
        call(pid, "/api/event", {"type": "question_shown", "question_id": q["id"]})
        if s.get("first_after"):
            print("【お知らせ】選択肢の問題はここまでです。最後に 1 問答えてください。")
    if MASK_ON:
        ms = mask_state(pid)
        txt = q["text"] + "\n" + "\n".join(q.get("options") or [])
        if txt not in ms["seen"]:
            ms["seen"] += "\n" + txt
            save_mask_state(pid, ms)
    label = "最後の問題" if s["phase"] == "after" else f"{s['index'] + 1} 問目"
    print(f"=== {label}  形式: {'選択式' if q['type'] == 'choice' else '記述式'}  対話システム: {'使える' if q['dialogue_enabled'] else '使えない'}")
    print(q["text"])
    for i, o in enumerate(q.get("options") or [], 1):
        print(f"  {i}. {o}")
    print(s["instructions"]["with_dialogue" if q["dialogue_enabled"] else "without_dialogue"])
    if history and s["messages"]:
        print("--- これまでの対話（全問題） ---")
        for x in s["messages"]:
            print(f"[{x['seq']} 問目] {'あなた' if x['role'] == 'user' else '対話システム'}: "
                  f"{x['content'] if x['role'] == 'user' else mask_text(pid, x['content'])}")


def main():
    pid, cmd, *rest = sys.argv[1:]
    if cmd == "start":
        print(call(pid, "/api/start", {"participant_id": pid, "start_button": rest[0]}))
        call(pid, "/api/advance", {"to": "demo"})
        call(pid, "/api/advance", {"to": "test"})
        print(RULES)
        show(pid)
    elif cmd == "show":
        show(pid)
    elif cmd == "chat":
        s = call(pid, "/api/state")
        t0 = time.time()
        msg = unmask_question(pid, rest[0])
        if msg != rest[0]:
            print(f"（送った質問：{msg}）")
        r = call(pid, "/api/chat", {"question_id": s["question"]["id"], "message": msg})
        if "reply" in r:
            print(f"対話システム（{time.time() - t0:.0f} 秒）:\n{mask_text(pid, r['reply'])}")
        else:
            print("エラー:", r.get("error"), r.get("_status"))
    elif cmd == "guess":
        s = call(pid, "/api/state")
        q = s["question"]
        k = sum(1 for line in (DIR / f"{pid}.basis.jsonl").read_text().splitlines() if json.loads(line)["question_id"] == q["id"]) \
            if (DIR / f"{pid}.basis.jsonl").exists() else 0
        canon = sorted(q["options"] or [""])  # 選択肢の並びが違っても、対になる 2 人で同じ選択肢を選ぶ
        pick = canon[random.Random(f"{pid.split('-')[0]}|{q['id']}|{k}|guess").randrange(len(canon))]
        print(f"推測で選ぶ番号: {(q['options'] or [''] ).index(pick) + 1}")
    elif cmd == "answer":
        s = call(pid, "/api/state")
        q = s["question"]
        m = meta(pid)
        if q["type"] == "choice":
            with open(DIR / f"{pid}.basis.jsonl", "a") as f:
                f.write(json.dumps({"presentation_id": s["presentation_id"], "question_id": q["id"], "answer": rest[0],
                                    "basis": rest[1] if len(rest) > 1 else "", "options": q["options"], "t": time.time()},
                                   ensure_ascii=False) + "\n")
        el = round(time.time() - m["shown"], 1) if m.get("pres") == s["presentation_id"] else None
        ans = int(rest[0]) if q["type"] == "choice" else rest[0]
        r = call(pid, "/api/answer", {"question_id": q["id"], "presentation_id": s["presentation_id"], "answer": ans, "elapsed_sec": el})
        if "result" in r:
            print("結果:", "正解です。" if r["result"] == "correct" else "不正解です。")
        elif r.get("error"):
            print("エラー:", r.get("error"), r.get("_status"))
        if r.get("stage") == "test":
            show(pid, history=False)
        elif r.get("stage"):
            print("現在の画面:", r["stage"])
    elif cmd == "survey":
        s = call(pid, "/api/state")
        print(json.dumps(s.get("survey"), ensure_ascii=False, indent=1))
    elif cmd == "survey_submit":
        print(call(pid, "/api/survey", {"responses": json.loads(rest[0])}))


if __name__ == "__main__":
    main()
