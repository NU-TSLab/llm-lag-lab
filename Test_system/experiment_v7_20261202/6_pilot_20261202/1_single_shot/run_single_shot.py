"""単発の質問と、重複する専門語彙の除去の確認（2026-12-02）
- 確認用ポート 3102 の model_server_v12 に直接送る（本番の 3101・5050 には触れない）
- 1. 単発：cases.json の質問を、推定あり・なしの両方で 1 問ずつ（履歴なし）送る → single.jsonl
- 2. 重複する専門語彙：会話を続けて送り、2 問目の推定を「それまでの発話あり（実際の処理）」と「なし（除去しなかった場合）」で比べる → seen.jsonl
     アプリ（app_v7）と同じく、LLM に渡す履歴（history）はその回の発話だけ、推定用の seen_history は 1回目・2回目を通した全発話
- 使い方（Test_system で）：../rakuten-env/bin/python experiment_v7_20261202/6_pilot_20261202/1_single_shot/run_single_shot.py [single|seen]"""
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = os.getenv("EXP_TEST_MODEL_URL", "http://127.0.0.1:3102")


def post(path, body, timeout=600):
    req = urllib.request.Request(URL + path, headers={"Content-Type": "application/json"},
                                 data=json.dumps(body, ensure_ascii=False).encode())
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r), round(time.time() - t, 2)


def brief(res: dict) -> dict:
    tr = res.get("estimation_trace") or {}
    sp = tr.get("specialized") or {}
    ctx = sp.get("context") or {}
    return {"level": res.get("comprehension"), "sentence": res.get("sentence_score"), "vocab": res.get("vocab_score"),
            "vocab_before_exclusion": ctx.get("score_without_context"),
            "excluded": ctx.get("excluded"),
            "terms": [(t.get("term"), t.get("value"), t.get("matched"), t.get("context_excluded")) for t in sp.get("terms", [])],
            "neighbors": [(n["difficulty"], n["text"]) for n in (tr.get("sentence") or {}).get("neighbors", [])]}


def single():
    cases = json.load(open(os.path.join(HERE, "cases.json"), encoding="utf-8"))["cases"]
    with open(os.path.join(HERE, "single.jsonl"), "w", encoding="utf-8") as f:
        for c in cases:
            for cond in ("with", "without"):
                res, sec = post("/query", {"history": [{"role": "user", "content": c["q"]}], "condition": cond})
                row = {**c, "condition": cond, "sec": sec, "response": res.get("response"), "est": brief(res),
                       "v10_check": res.get("v10_check"), "error": res.get("error")}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{c['id']} {cond}] 想定 {c['expected']} → {row['est']['level']}  {sec}s  {c['q'][:30]}", flush=True)


# 会話の流れ：chat1 = 1回目の発話、chat2 = 2回目の発話（2回目の history には 1回目を入れない。seen_history には入れる）
SEQS = [
    {"id": "S1", "name": "応答の語をまねる（直前の応答に出た語を使う）",
     "chat1": ["信号の研究ってどんなことをしているの？", "@echo"], "chat2": []},
    {"id": "S2", "name": "応答の語をまねる（書いておいた質問）",
     "chat1": ["遺伝的アルゴリズムを使った信号の研究について教えて", "その遺伝的アルゴリズムの突然変異と交叉で、オフセットはどうやって決めたの？"], "chat2": []},
    {"id": "S3", "name": "1回目に出た語を 2回目に使う",
     "chat1": ["AIで信号を動かす研究について教えて"], "chat2": ["DQNの報酬って、何を基準に決めているんですか？"]},
    {"id": "S4", "name": "自分が使った語・意味を尋ねた語",
     "chat1": ["DQNって何？", "DQNはどうやって信号の長さを学習するの？"], "chat2": []},
    {"id": "S5", "name": "対照（前に出ていない新しい語）",
     "chat1": ["信号の研究ってどんなことをしているの？", "CNN-LSTMによる滞留長予測のRMSEはどのくらいでしたか？"], "chat2": []},
]


def echo_question(prev_answer: str) -> str:
    """直前の応答に出た専門語（新しい辞書で難易度 1 以上、長い順に 3 語）をそのまま使った質問"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "2_model_server"))
    d = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "difficulty_v2", "new_technical_terms.json"),
                       encoding="utf-8"))
    terms = sorted({t["term"] for t in d if t["level"] >= 1 and len(t["term"]) >= 2 and t["term"] in prev_answer}, key=len, reverse=True)[:3]
    if not terms:
        return "さっきの説明をもう少し詳しく教えて"
    return "さっきの" + "と".join(f"「{t}」" for t in terms) + "って、どう関係しているんですか？"


def seen():
    out = open(os.path.join(HERE, "seen.jsonl"), "w", encoding="utf-8")
    for s in SEQS:
        all_turns = []  # seen_history 用（1回目・2回目を通して）
        for phase in ("chat1", "chat2"):
            hist = []  # LLM に渡す履歴（その回だけ）
            for q in s[phase]:
                if q == "@echo":
                    q = echo_question(all_turns[-1]["content"])
                user = {"role": "user", "content": q}
                res, sec = post("/query", {"history": hist + [user], "seen_history": all_turns + [user], "condition": "with"})
                # 除去しなかった場合（それまでの発話を渡さない）の推定
                alone, _ = post("/estimate", {"text": q, "seen_history": [user]})
                row = {"seq": s["id"], "name": s["name"], "phase": phase, "turn": len(hist) // 2 + 1, "q": q, "sec": sec,
                       "with_seen": brief(res), "without_seen": {"level": alone["comprehension"], "sentence": alone["sentence_score"],
                                                                 "vocab": alone["vocab_score"]},
                       "response": res.get("response")}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                w = row["with_seen"]
                print(f"[{s['id']} {phase}] {q[:40]}\n   除去あり {w['level']}（専門 {w['vocab_before_exclusion']}→{w['vocab']}、文章 {w['sentence']:.2f}）"
                      f" / 除去なし {alone['comprehension']}（専門 {alone['vocab_score']}）  除いた語 {[(e['term'], e['reason']) for e in w['excluded'] or []]}",
                      flush=True)
                hist += [user, {"role": "assistant", "content": res["response"]}]
                all_turns += [user, {"role": "assistant", "content": res["response"]}]
    out.close()


if __name__ == "__main__":
    what = sys.argv[1:] or ["single", "seen"]
    if "seen" in what:
        seen()
    if "single" in what:
        single()
