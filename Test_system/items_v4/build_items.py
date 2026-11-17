#!/usr/bin/env python3
# ▶️ items_v4/build_items.py（2026-11-17）：テスト問題 traffic-v4 の原稿から、実験アプリが読む JSON を作る
# - 設計：内容 4 区分（背景・目的／方法／結果／考察）× 理解度 3 段階（低・中・高）= 1 回 12 問
#   テスト1 = A 版、テスト2 = B 版（同じ区分・段階を別の研究の話題で作った平行版）。全員に同じ問題を出す（tests 形式）
# - 文の体裁：低 = 専門語を使わない日常の言葉／中 = 専門語は（ ）で易しい説明を付ける／高 = 専門語を説明なしで使う
# - ねらい：推定なし条件（専門的な回答）では、易しい言葉で問う「低」「中」の問題でも正答できないかを見る
# - 原稿は items_src.py（このフォルダ）。添削で直した問題は、版の履歴を revisions に残す
#   使い方: python build_items.py → test_items_traffic_v4.json
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from items_src import ITEMS, VERSION, REVISIONS  # noqa: E402

CATS = ["背景・目的", "方法", "結果", "考察"]
LEVELS = ["低", "中", "高"]


def main():
    tests = {"test1": [], "test2": []}
    for form, name in (("A", "test1"), ("B", "test2")):
        for c in CATS:
            for lv in LEVELS:
                hit = [it for it in ITEMS if it["form"] == form and it["category"] == c and it["difficulty"] == lv]
                assert len(hit) == 1, (form, c, lv, len(hit))
                it = dict(hit[0])
                assert len(it["options"]) == 4 and it["correct"] and all(0 <= k < 4 for k in it["correct"])
                tests[name].append(it)
    out = {
        "version": VERSION,
        "is_sample": False,
        "description": ("traffic-v4。内容 4 区分（背景・目的／方法／結果／考察）× 理解度 3 段階（低・中・高）で各版 12 問。各回はその版の 12 問から段階ごとに 3 問ずつランダムに選んで 9 問を出す（per_test）。"
                        "test1 = A 版、test2 = B 版（平行版）。どの 9 問を出すかと出題順は参加者ごとにランダム（token で決まる）。"
                        "低 = 専門語を使わない、中 = 専門語に易しい説明を付ける、高 = 専門語を説明なしで使う。"
                        "category・form・sources・explanation・style・review は集計・確認用で参加者には表示されない"),
        "design": {"categories": CATS, "levels": LEVELS, "forms": {"test1": "A", "test2": "B"}},
        # 2026-11-17：各回の 12 問から、段階ごとに 3 問ずつランダムに選んで 9 問出す（items_select_v3.py、app_v3.py が使う）
        "per_test": {"低": 3, "中": 3, "高": 3},
        "revisions": REVISIONS,
        "tests": tests,
    }
    p = os.path.join(HERE, "test_items_traffic_v4.json")
    with open(p, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("書き出し:", p, {k: len(v) for k, v in tests.items()})


if __name__ == "__main__":
    main()
