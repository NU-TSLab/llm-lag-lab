# ▶️ items_select_v3.py（2026-11-17）：テスト問題の出し方（app_v3.py が使う。items.py は変更しない）
# - 問題ファイルが tests 形式（test1 = A 版 12 問、test2 = B 版 12 問）で、per_test（{"低": 3, "中": 3, "高": 3}）があるとき、
#   各回の 12 問から、理解度の段階ごとに per_test 問ずつランダムに選んで出す（1 回 9 問、低・中・高が 3 問ずつ）
# - 選び方と出題順は参加者ごとに決まる（token から作った乱数。再読み込みしても、採点のときも同じ問題・同じ順）
# - per_test がない問題ファイルは items.py と同じ動き
import random

import items as base


def _per_test(test_items: dict):
    return test_items.get("per_test") if "tests" in test_items else None


def test_count(test_items: dict) -> int:
    pt = _per_test(test_items)
    return sum(pt.values()) if pt else base.test_count(test_items)


def ordered_test_items(test_items: dict, name: str, seed: str) -> list[dict]:
    pt = _per_test(test_items)
    if not pt:
        return base.ordered_test_items(test_items, name, seed)
    rng = random.Random(f"{seed}:{name}:pick")
    chosen = []
    for d in base.DIFFICULTIES:
        group = sorted((it for it in test_items["tests"][name] if it["difficulty"] == d), key=lambda it: it["id"])
        k = pt.get(d, 0)
        if len(group) < k:
            raise base.ItemFileError(f"{name} の難易度「{d}」の問題が {len(group)} 問しかありません（{k} 問必要）")
        chosen += rng.sample(group, k)
    random.Random(f"{seed}:{name}").shuffle(chosen)
    return chosen


def install(experiment_module) -> None:
    """experiment.py が読み込んだ関数を差し替える（画面に出す問題と採点の両方がこれを使う）"""
    experiment_module.ordered_test_items = ordered_test_items
    experiment_module.test_count = test_count
