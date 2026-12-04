"""低の問題が「推定あり・理解度 低 の応答でも、基本の質問だけで答えられるか」を確かめる（2026-12-04）
- ユーザーの要件：少なくとも低の問題は、推定ありで低のような応答が来ても答えられる問題にする
- テスト用サーバー（3102。本番と同じ model_server_v15・混合・低の境 1.2 に EXP_ALLOW_FORCE_LEVEL=1）に、
  推定あり（with）・理解度を 低 に固定（force_level）して、研究ごとに基本 5 問の会話を RUNS 回ずつ行う
    基本 5 問：〇〇について教えて → 目的 → どうやって確かめた → 結果 → 今後の課題（run_depth_check_v7_3.py と同じ）
- 判定（LLM）：run_depth_check_v7_3.py より厳しくする。回答文に「はっきり書かれている」ことだけで選び、推測はしない。
  support が full で、正答と完全に一致したときだけ「答えられる」。全回で答えられた問題を合格とする（さらに人が応答と照合する）
- 使い方（Test_system で、3102 を起動してから）：
    ../rakuten-env/bin/python experiment_v7_20261202/5_verification_20261202/run_low_check_v7.py talk     会話を集める（low_talk_v7.jsonl）
    ../rakuten-env/bin/python experiment_v7_20261202/5_verification_20261202/run_low_check_v7.py judge    低の問題を判定（low_judge_v7.json・.txt）
"""
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(TS, "items_v4"))
import review_items as rv  # noqa: E402

URL = os.getenv("MODEL_URL", "http://127.0.0.1:3102") + "/query"
ITEMS_FILE = os.getenv("ITEMS_FILE", os.path.join(os.path.dirname(HERE), "3_test_items", "test_items_traffic_v7.json"))
TALK = os.path.join(HERE, "low_talk_v7.jsonl")
OUT = os.path.join(HERE, "low_judge_v7")
RUNS = int(os.getenv("RUNS", "2"))

STUDIES = {
    "16_0010": "道路の長さから最初の候補を作る研究",
    "16_6009": "候補の一部をランダムに変える突然変異に注目した研究",
    "16_1023": "信号待ちの車の台数を AI で予測する研究",
    "16_2023005": "AI が青の長さを決める信号の研究",
    "16_5013": "前の結果を引き継いで信号の設定を探し続ける研究",
    "16_5003": "オフセットを粗く探してから細かく探す研究",
    "16_8017": "青の割合や交差点の間の距離の影響を調べた研究",
}
BASIC = ["{name}について教えて。", "その研究の目的は何？", "どうやって確かめたの？", "結果はどうだった？", "今後の課題は？"]


def query(history):
    req = urllib.request.Request(URL, headers={"Content-Type": "application/json"},
                                 data=json.dumps({"history": history, "condition": "with", "force_level": "低"}).encode())
    t = time.time()
    for k in range(2):
        try:
            return json.load(urllib.request.urlopen(req, timeout=300)), round(time.time() - t, 1)
        except Exception as e:  # noqa: BLE001
            if k == 1:
                return {"response": "", "error": f"{type(e).__name__}: {e}"}, round(time.time() - t, 1)
            time.sleep(5)


def talk():
    done = set()
    if os.path.exists(TALK):
        done = {(r["pid"], r["run"]) for r in map(json.loads, open(TALK, encoding="utf-8"))}
    with open(TALK, "a", encoding="utf-8") as f:
        for run in range(1, RUNS + 1):
            for pid, name in STUDIES.items():
                if (pid, run) in done:
                    continue
                hist, turns = [], []
                for q in BASIC:
                    q = q.format(name=name)
                    hist.append({"role": "user", "content": q})
                    r, sec = query(hist)
                    a = r.get("response", "")
                    hist.append({"role": "assistant", "content": a})
                    turns.append({"q": q, "a": a, "level": r.get("comprehension"), "sec": sec, "error": r.get("error")})
                    print(f"[run{run} {pid}] {sec}s [{r.get('comprehension')}] {q}", flush=True)
                f.write(json.dumps({"pid": pid, "run": run, "turns": turns}, ensure_ascii=False) + "\n")
                f.flush()


def judge_one(it, text):
    sys_ = ("あなたは厳しい採点者です。与えられた『回答文』にはっきり書かれていることだけを根拠に、多肢選択問題を解いてください。"
            "あなた自身の知識は使わず、推測もしないでください。手順や数値が書かれていても、問題が問う理由・内容そのものが"
            "書かれていなければ、その選択肢は選ばないでください。")
    user = ("［回答文］\n" + text + "\n\n［問題］（あてはまる選択肢をすべて選ぶ）\n" + rv.item_text(it) +
            '\n\nJSON だけで：{"selected":[番号...],"support":"full|partial|none","quote":"根拠にした回答文の一部（そのまま抜き出す）"}'
            "（support = 正しい選択肢を選ぶのに必要な内容が、回答文にはっきり書かれていたか）")
    j = rv.parse_json(rv.llm(sys_, user, 900))
    try:
        sel = sorted(int(x) for x in j.get("selected") or [])
    except Exception:  # noqa: BLE001
        sel = None
    return {"selected": sel, "support": j.get("support"), "quote": j.get("quote"),
            "ok": sel == sorted(it["correct"]) and j.get("support") == "full"}


def judge(levels=("低",)):
    data = json.load(open(ITEMS_FILE, encoding="utf-8"))
    talks = {}
    for r in map(json.loads, open(TALK, encoding="utf-8")):
        talks.setdefault(r["pid"], []).append(r)
    res, lines = [], [f"低の問題（{data['version']}）：推定あり・理解度 低 に固定、基本 5 問の会話（{RUNS} 回）だけで答えられるか（{time.strftime('%Y-%m-%d %H:%M')}）"]
    for t in data["tests"].values():
        for it in t:
            if it["difficulty"] not in levels:
                continue
            runs = []
            for r in sorted(talks.get(it["sources"][0], []), key=lambda x: x["run"]):
                text = "\n\n".join(f"Q: {x['q']}\nA: {x['a']}" for x in r["turns"])
                runs.append({"run": r["run"], **judge_one(it, text)})
            ok = bool(runs) and all(x["ok"] for x in runs)
            res.append({"id": it["id"], "difficulty": it["difficulty"], "ok": ok, "runs": runs})
            lines.append(f"{it['id']} {it['difficulty']} {'合格' if ok else '不合格'}  " +
                         " ".join(f"run{x['run']}:{'○' if x['ok'] else '×'}({x['support']},{x['selected']})" for x in runs))
            print(lines[-1], flush=True)
    json.dump(res, open(OUT + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(OUT + ".txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"talk": talk, "judge": judge}[sys.argv[1]]()
