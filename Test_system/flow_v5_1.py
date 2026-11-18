# ▶️ flow_v5_1.py（2026-11-18）：flow_v5.py（予備実験5で使った版）はそのまま残し、テストの答えを聞く質問の判定だけを差し替える
# - 予備実験5で、判定した 6 件がすべて誤り（P007 が 4 件、P008・P010 が 1 件ずつ）。
#   原因：テストの問題文が画面の 3 つの問いと同じ言い回し（「信号の動かし方を AI に任せる」など）を使っていて、12 字の一致で判定していた。
#   P007 の 2 件目は、断られた参加者が書いた「テストの答えを聞いてるわけじゃないです」に反応した
# - v5.1 の判定：次のどれかのときだけ
#   1. 「テストの答え」「選択肢」「正解は」「何番」「問3」などの言い方（「〜わけじゃない」「〜ではなく」の打ち消しは除く）
#   2. テストの選択肢（15 字以上）を 2 つ以上、そのまま貼り付けた
#   3. テストの問題文（20 字以上）を、そのまま貼り付けた
import re

import flow_v5

ASK_RE = flow_v5.ASK_RE
NEG_RE = re.compile(r"(わけ(じゃ|では)な|ではなく|じゃなく|じゃないです|ではありません)")


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def build_detector(test_items: dict, tasks: dict):
    options, stems = [], []
    for its in test_items["tests"].values():
        for it in its:
            stems += [_norm(it["question"])] if len(_norm(it["question"])) >= 20 else []
            options += [_norm(o) for o in it["options"] if len(_norm(o)) >= 15]

    def detect(text: str):
        t = _norm(text)
        if any(s in t for s in stems):
            return "テストの問題文の貼り付け"
        if sum(o in t for o in options) >= 2:
            return "テストの選択肢の貼り付け"
        m = ASK_RE.search(t)
        if m and not NEG_RE.search(t):
            return f"テストの答えを聞く言い方（{m.group(0)}）"
        return None
    return detect


def install(experiment_module, exp, survey1, survey2, tasks) -> None:
    flow_v5.build_detector = build_detector  # flow_v5.install が名前で呼ぶ
    flow_v5.install(experiment_module, exp, survey1, survey2, tasks)
