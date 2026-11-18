#!/usr/bin/env python3
# ▶️ items_v5_1/build_v5_1.py（2026-11-18）：v5.1 の課題・テスト・アンケート。items_v5/build_v5.py（予備実験5で使った版）はそのまま残し、
#   その原稿を読み込んで、予備実験5で見つかった 2 点だけを直して items_v5_1/ に書き出す
#   1. a2 の誤りの選択肢 1「車の量が時間帯や曜日で変わるので、一度決めたずれがすぐに合わなくなること」：
#      システムの回答（共通プロンプトの背景の文）がこの内容を説明しており、12 人中 7 人が選んだ（回答から見ると正解になる）→ 別の選択肢にした
#   2. 課題 chat2 の問い 1「前の研究と比べて」：研究A のことだと誤解された（P001・P011）→「前の研究（交差点 1 つだけを対象にした研究）」と書いた
#   使い方: python build_v5_1.py → tasks_v5_1.json・test_items_v5_1.json・survey1_v5_1.json・survey2_v5_1.json
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "items_v5"))
import build_v5 as v5  # noqa: E402

VERSION_TEST = "traffic-v5.1-2026-11-18a"
VERSION_TASK = "tasks-v5.1-2026-11-18a"
A2_OLD = "車の量が時間帯や曜日で変わるので、一度決めたずれがすぐに合わなくなること"
A2_NEW = "道路ごとに決められた速さが違うので、同じずれをそのまま使えないこと"
Q1_OLD = "なぜ信号の動かし方を AI に任せようとしているのか。前の研究と比べて、何を広げたのか。"
Q1_NEW = "なぜ信号の動かし方を AI に任せようとしているのか。前の研究（交差点 1 つだけを対象にした研究）と比べて、何を広げたのか。"


def main():
    test1, test2 = copy.deepcopy(v5.TEST1), copy.deepcopy(v5.TEST2)
    a2 = next(it for it in test1 if it["id"] == "a2")
    assert a2["options"][1] == A2_OLD
    a2["options"][1] = A2_NEW
    a2["evidence"] += "。v5.1：誤り 1 を差し替え（時間帯の話はシステムの回答の背景に出るため）"
    tasks = copy.deepcopy(v5.TASKS)
    tasks["version"] = VERSION_TASK
    q = tasks["chat2"]["questions"]
    assert q[0] == Q1_OLD
    q[0] = Q1_NEW
    tests = {"version": VERSION_TEST, "is_sample": False, "single_answer": True,
             "description": "traffic-v5.1。items_v5（traffic-v5c）の a2 の誤りの選択肢 1 だけを差し替えた版。ほかは同じ",
             "tests": {"test1": test1, "test2": test2}}
    s1 = dict(v5.SURVEY1, version="survey1-v5.1-2026-11-18a")
    s2 = dict(v5.SURVEY2, version="survey2-v5.1-2026-11-18a")
    for obj, fn in ((tasks, "tasks_v5_1.json"), (tests, "test_items_v5_1.json"), (s1, "survey1_v5_1.json"), (s2, "survey2_v5_1.json")):
        with open(os.path.join(HERE, fn), "w") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
        print("書き出し:", fn)


if __name__ == "__main__":
    main()
