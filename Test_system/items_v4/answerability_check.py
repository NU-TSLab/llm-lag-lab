#!/usr/bin/env python3
# ▶️ items_v4/answerability_check.py（2026-11-17）：システムの回答で、テスト問題が解けるか・条件で回答の構造がどう変わるかの確認
# - 各問題について、参加者がしそうな質問を 1 つ（QUESTIONS）、4 通りで確認用モデルサーバーに送る
#   推定なし（without）／推定あり・理解度を 低・中・高 に固定（with + force_level。EXP_ALLOW_FORCE_LEVEL=1 のサーバーだけ）
# - 判定（LLM）：回答文だけを根拠に問題を解く。回答から言えない選択肢は選ばない → 正答と一致するか（解けるか）
# - 構造：文字数・文の数・専門語の数（review_items.JARGON）・回答文の理解度推定（/estimate、LLM なし）
#   使い方: ../../rakuten-env/bin/python answerability_check.py [出力.json]   （モデルサーバー MODEL_URL、既定 3102）
import json, os, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import review_items as rv  # noqa: E402  （LLM の接続・JARGON・item_text）

MODEL_URL = os.getenv("MODEL_URL", "http://127.0.0.1:3102")
ITEMS = {it["id"]: it for t in json.load(open(os.path.join(HERE, "test_items_traffic_v4.json")))["tests"].values() for it in t}

QUESTIONS = {
    "V4-A-BG-L": "この研究では、信号の何を調整しているんですか？",
    "V4-A-BG-M": "信号のずれを遺伝的アルゴリズムで探す研究では、何が課題になっているんですか？",
    "V4-A-BG-H": "適応型GAの研究で、交通量が変わったときにオフセットをすぐ変えると何が問題なんですか？従来手法の問題点も教えてください。",
    "V4-A-ME-L": "一番いい信号の設定は、どうやって探しているんですか？",
    "V4-A-ME-M": "標準路長を使って最初の候補を作る方法では、具体的にどんな候補を作るんですか？",
    "V4-A-ME-H": "複数交差点のDQNの研究では、報酬と出力はどう設計されていますか？",
    "V4-A-RE-L": "道路の長さと車の速さから最初の候補を作るやり方は、ふつうのやり方と比べてどうだったんですか？",
    "V4-A-RE-M": "序盤・中盤・終盤でわざと車を止める交差点を比べた研究の結果は？それをGAの出発点に使うとどうなりましたか？",
    "V4-A-RE-H": "停止オフセットを初期個体から除外した手法の結果を、従来手法と比べて世代ごとの数値で教えてください。",
    "V4-A-DI-L": "最初のほうの交差点でわざと車を止めると、早く通り抜けられるのはなぜですか？",
    "V4-A-DI-M": "突然変異で変化した回数が少ない信号について、研究はどう考えたんですか？",
    "V4-A-DI-H": "滞留長予測でCNN-LSTMがCNNより誤差が小さかった理由は何ですか？",
    "V4-B-BG-L": "なんで信号の設定を、人じゃなくてコンピュータに探させるんですか？",
    "V4-B-BG-M": "赤信号で待つ車の台数を予測する研究は、どういう背景と目的でやっているんですか？",
    "V4-B-BG-H": "探索範囲を制限するGAの研究では、従来のGAのどこが問題だとしていますか？",
    "V4-B-ME-L": "信号の設定がいいかどうかは、何で判断しているんですか？",
    "V4-B-ME-M": "可変分解能の研究では、探す時間を短くするためにどんな工夫をしたんですか？",
    "V4-B-ME-H": "停止オフセットはどうやって計算して、初期個体の生成にどう使ったんですか？",
    "V4-B-RE-L": "AIが青の長さを決める信号は、いつも同じ長さの信号と比べてどうだったんですか？",
    "V4-B-RE-M": "適応型GAを交通量が変わる道路で試した結果はどうでしたか？",
    "V4-B-RE-H": "初期個体群の生成方法を比べた研究で、提案手法1と2の平均ATTと標準偏差、有意差はどうでしたか？",
    "V4-B-DI-L": "ずれを2通りだけにして大まかに探すやり方が、信号の多い道路で役に立ったのはなぜですか？",
    "V4-B-DI-M": "スプリットを30%と70%に変えた研究からは、何が言えたんですか？",
    "V4-B-DI-H": "DQNの研究では、なぜサイクル長を固定したんですか？",
}
SETTINGS = [("without", None), ("with", "低"), ("with", "中"), ("with", "高")]


def query(q, condition, force):
    body = {"history": [{"role": "user", "content": q}], "condition": condition}
    if force:
        body["force_level"] = force
    req = urllib.request.Request(MODEL_URL + "/query", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        res = json.loads(r.read())
    return res, time.time() - t0


def estimate(text):
    req = urllib.request.Request(MODEL_URL + "/estimate", data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        e = json.loads(r.read())
    return {"level": e["comprehension"], "sentence": e["sentence_score"], "vocab": e["vocab_score"]}


def judge(it, answer):
    sys_ = ("あなたは採点者です。与えられた『回答文』に書かれていることだけを根拠に、多肢選択問題を解いてください。"
            "あなた自身の知識は使わないでください。回答文から正しいと判断できない選択肢は選ばないでください。")
    user = ("［回答文］\n" + answer + "\n\n［問題］（あてはまる選択肢をすべて選ぶ）\n" + rv.item_text(it) +
            '\n\nJSON だけで：{"selected":[番号...],"support":"full|partial|none","reason":"短く"}'
            "（support = 正しい選択肢を選ぶのに必要な内容が回答文にどれだけ書かれていたか）")
    return rv.parse_json(rv.llm(sys_, user, 800))


def structure(text):
    sents = [s for s in re.split(r"[。！？\n]", text) if s.strip()]
    return {"chars": len(text), "sentences": len(sents), "jargon": sum(text.count(w) for w in rv.JARGON),
            "jargon_kinds": sorted({w for w in rv.JARGON if w in text})}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "review", "answerability_v4.2.json")
    res = []
    only = set(os.getenv("ONLY", "").split(",")) - {""}
    for iid, q in QUESTIONS.items():
        if only and iid not in only:
            continue
        it = ITEMS[iid]
        for cond, force in SETTINGS:
            r, sec = query(q, cond, force)
            ans = r.get("response", "")
            j = judge(it, ans)
            sel = j.get("selected")
            try:
                sel = sorted(int(x) for x in sel)
            except Exception:  # noqa: BLE001
                sel = None
            row = {"id": iid, "difficulty": it["difficulty"], "category": it["category"], "question": q,
                   "setting": cond if not force else f"with_{force}", "used_level": r.get("comprehension"),
                   "response": ans, "sec": round(sec, 1), "structure": structure(ans), "estimate": estimate(ans),
                   "judge_selected": sel, "correct": it["correct"], "solved": sel == sorted(it["correct"]),
                   "partial": sum(((k in (sel or [])) == (k in it["correct"])) for k in range(4)) / 4,
                   "support": j.get("support"), "judge_reason": j.get("reason")}
            res.append(row)
            print(iid, row["setting"], row["used_level"], row["sec"], "s solved" if row["solved"] else "s ×", row["support"], flush=True)
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
