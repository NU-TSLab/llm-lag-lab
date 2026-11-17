#!/usr/bin/env python3
# ▶️ items_v4/novice_proxy_judge.py（2026-11-17）：answerability_check の回答で、確定版の問題が解けるかを 2 通りで判定し直す
#   1. そのまま：回答文だけを根拠に解く
#   2. 初学者の近似：回答文の研究の専門語（review_items.JARGON と英字の略語）を「□□」に伏せてから解く
#      （専門語の意味が分からない読み手を近似する。（ ）の易しい説明は残るので、説明付きの専門語は伝わる）
#   使い方: python novice_proxy_judge.py 出力.json 回答1.json [回答2.json ...]（後のファイルが同じ id・設定を上書き）
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import review_items as rv  # noqa: E402
from answerability_check import judge  # noqa: E402

ITEMS = {it["id"]: it for t in json.load(open(os.path.join(HERE, "test_items_traffic_v4.json")))["tests"].values() for it in t}
TERMS = sorted(set(rv.JARGON) | {"遺伝的アルゴリズム", "平均旅行時間", "深層強化学習", "初期個体群", "近傍探索", "2値探索", "可変分解能",
                                  "停止オフセット", "無停止オフセット", "ニューラルネットワーク", "畳み込み", "時系列", "相対オフセット",
                                  "絶対オフセット", "サイクル長", "青時間スプリット", "有効青時間", "評価値", "解のばらつき"}, key=len, reverse=True)


def mask(text):
    t = text
    for w in TERMS:
        t = t.replace(w, "□□")
    t = re.sub(r"[A-Za-z][A-Za-z0-9\-]{1,}", "□□", t)
    return t


def score(it, sel):
    try:
        sel = sorted(int(x) for x in sel)
    except Exception:  # noqa: BLE001
        sel = []
    return sel, sel == sorted(it["correct"]), sum(((k in sel) == (k in it["correct"])) for k in range(4)) / 4


def main():
    out, srcs = sys.argv[1], sys.argv[2:]
    rows = {}
    for p in srcs:
        for r in json.load(open(p)):
            rows[(r["id"], r["setting"])] = r
    res = []
    for (iid, st), r in rows.items():
        it = ITEMS[iid]
        j1 = judge(it, r["response"])
        m = mask(r["response"])
        j2 = judge(it, m)
        s1, ok1, p1 = score(it, j1.get("selected"))
        s2, ok2, p2 = score(it, j2.get("selected"))
        res.append({"id": iid, "difficulty": it["difficulty"], "category": it["category"], "setting": st,
                    "chars": r["structure"]["chars"], "jargon": r["structure"]["jargon"], "masked_ratio": m.count("□□"),
                    "plain_selected": s1, "plain_solved": ok1, "plain_partial": p1,
                    "masked_selected": s2, "masked_solved": ok2, "masked_partial": p2, "masked_text": m})
        print(iid, st, "○" if ok1 else "×", "→伏せ字", "○" if ok2 else "×", flush=True)
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
