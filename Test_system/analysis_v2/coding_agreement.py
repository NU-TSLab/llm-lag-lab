# ▶️ analysis_v2/coding_agreement.py
# - 人（2人まで）と LLM の発話の種類の判定を突き合わせ、一致の度合いと最終の判定を出す（2026-11-12）
# - 入力（analysis_v2/out/coding/）：coding_sheet_A.csv・coding_sheet_B.csv（label 列を記入したもの）、llm_labels.csv（あれば）、
#   resolved.csv（あれば。話し合いで決めた判定：row_id,label）
# - 最終の判定（final_labels.csv）の決め方
#   1. resolved.csv にある行はその判定
#   2. 人の判定が全員一致 → その判定（source = human_agree）
#   3. 人が 2 人で食い違い、LLM がどちらかと同じ → その判定（source = majority）
#   4. それ以外 → 未決定（disagreements.csv に出す。話し合って resolved.csv に書き、もう一度実行する）
#   人が 1 人だけのときは、その人の判定（source = human_single）。人の判定がない行は LLM の判定（source = llm）
# - 一致の度合い：Cohen の κ（人どうし・人と LLM）と、種類ごとの食い違いの表。再質問（term + rephrase）かどうかの 2 値の κ も出す
# - 使い方: ../rakuten-env/bin/python analysis_v2/coding_agreement.py [--coders A B]

import argparse
import collections
import os

import common
from turn_analysis import REQUESTION_TYPES, TURN_TYPES

LABELS = list(TURN_TYPES)


def norm(x: str | None) -> str | None:
    x = (x or "").strip().lower()
    return x if x in TURN_TYPES else None


def kappa(a: list[str], b: list[str]) -> tuple[float | None, int]:
    pairs = [(x, y) for x, y in zip(a, b) if x and y]
    n = len(pairs)
    if not n:
        return None, 0
    po = sum(x == y for x, y in pairs) / n
    ca, cb = collections.Counter(x for x, _ in pairs), collections.Counter(y for _, y in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return (round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0), n


def confusion(a, b) -> str:
    m = collections.Counter((x, y) for x, y in zip(a, b) if x and y)
    head = "| | " + " | ".join(LABELS) + " |\n|" + "---|" * (len(LABELS) + 1) + "\n"
    return head + "\n".join(f"| {x} | " + " | ".join(str(m[(x, y)]) for y in LABELS) + " |" for x in LABELS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coders", nargs="+", default=["A", "B"])
    args = ap.parse_args()
    key = common.read_csv(os.path.join(common.CODING, "coding_key.csv"))
    human = {}
    for c in args.coders:
        path = os.path.join(common.CODING, f"coding_sheet_{c}.csv")
        if os.path.exists(path):
            rows = common.read_csv(path)
            bad = [r["row_id"] for r in rows if r.get("label", "").strip() and not norm(r["label"])]
            if bad:
                raise SystemExit(f"{path}: label の書き方が違う行があります（{', '.join(bad[:10])}）。{'/'.join(LABELS)} のどれかにしてください")
            human[c] = {r["row_id"]: norm(r.get("label")) for r in rows}
    llm_path = os.path.join(common.CODING, "llm_labels.csv")
    llm = {r["row_id"]: norm(r["label"]) for r in common.read_csv(llm_path)} if os.path.exists(llm_path) else {}
    res_path = os.path.join(common.CODING, "resolved.csv")
    resolved = {r["row_id"]: norm(r["label"]) for r in common.read_csv(res_path)} if os.path.exists(res_path) else {}

    ids = [k["row_id"] for k in key]
    cols = {**{f"人{c}": [human[c].get(i) for i in ids] for c in human}, **({"LLM": [llm.get(i) for i in ids]} if llm else {})}
    lines = ["# 発話の種類の判定：一致の度合い", "",
             f"- 発話 {len(ids)} 件。判定した人：{', '.join(human) or 'なし'}、LLM：{'あり' if llm else 'なし'}",
             "- κ の目安：0.61〜0.80 = かなり一致、0.81 以上 = ほぼ一致（Landis & Koch）。0.6 未満なら判定基準を見直して判定し直す", ""]
    names = list(cols)
    lines += ["| 組み合わせ | κ（5 種類） | κ（再質問かどうか） | 件数 |", "|---|---|---|---|"]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = cols[names[i]], cols[names[j]]
            k5, n = kappa(a, b)
            k2, _ = kappa([x and str(x in REQUESTION_TYPES) for x in a], [y and str(y in REQUESTION_TYPES) for y in b])
            lines.append(f"| {names[i]} と {names[j]} | {k5} | {k2} | {n} |")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            lines += ["", f"## 食い違いの表（行 = {names[i]}、列 = {names[j]}）", "", confusion(cols[names[i]], cols[names[j]])]

    final, disagree = [], []
    for k in key:
        i = k["row_id"]
        hs = [human[c].get(i) for c in human if human[c].get(i)]
        lab, src = None, None
        if resolved.get(i):
            lab, src = resolved[i], "resolved"
        elif len(hs) >= 2 and len(set(hs)) == 1:
            lab, src = hs[0], "human_agree"
        elif len(hs) == 2 and llm.get(i) in hs:
            lab, src = llm[i], "majority"
        elif len(hs) == 1 and len(human) == 1:
            lab, src = hs[0], "human_single"
        elif not hs and llm.get(i):
            lab, src = llm[i], "llm"
        if lab:
            final.append({"exchange_id": k["exchange_id"], "row_id": i, "label": lab, "source": src})
        else:
            disagree.append({"row_id": i, **{f"human_{c}": human[c].get(i) or "" for c in human}, "llm": llm.get(i) or ""})
    common.write_csv(os.path.join(common.CODING, "final_labels.csv"), final, ["exchange_id", "row_id", "label", "source"])
    common.write_csv(os.path.join(common.CODING, "disagreements.csv"), disagree)
    cnt = collections.Counter(f["source"] for f in final)
    lines += ["", "## 最終の判定", "", f"- 決まった {len(final)} 件（{dict(cnt)}）、未決定 {len(disagree)} 件（disagreements.csv）"]
    txt = "\n".join(lines) + "\n"
    with open(os.path.join(common.CODING, "agreement.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
