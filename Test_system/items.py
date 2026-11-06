# ▶️ items.py
# - テスト問題・アンケート項目の読み込みと形式チェック
# - 形式に誤りがあれば起動時に例外を出し、実験中に壊れた問題が出ないようにする

import hashlib
import json
import random

TEST_NAMES = ("test1", "test2")
DIFFICULTIES = ("低", "中", "高")
SURVEY_TYPES = ("likert", "choice", "text")


class ItemFileError(ValueError):
    pass


def _read(path: str) -> tuple[dict, str]:
    with open(path, "rb") as f:
        raw = f.read()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()[:16]


def _check_test_item(path: str, it: dict, seen: set):
    iid = it.get("id")
    if not iid or iid in seen:
        raise ItemFileError(f"{path}: id が空または重複しています ({iid})")
    seen.add(iid)
    opts = it.get("options")
    if not isinstance(opts, list) or len(opts) != 4:
        raise ItemFileError(f"{path}: {iid} の選択肢は4つにしてください")
    correct = it.get("correct")
    if (not isinstance(correct, list) or not correct
            or any(not isinstance(c, int) or not 0 <= c < 4 for c in correct)
            or len(set(correct)) != len(correct)):
        raise ItemFileError(f"{path}: {iid} の correct は 0〜3 の番号のリストにしてください")
    if it.get("difficulty") not in DIFFICULTIES:
        raise ItemFileError(f"{path}: {iid} の difficulty は 低/中/高 のいずれかにしてください")
    if not it.get("question"):
        raise ItemFileError(f"{path}: {iid} の question が空です")


def load_test_items(path: str) -> dict:
    """2つの形式に対応する
    - tests 形式: tests.test1 / tests.test2 に出す問題をそのまま並べる（全員が同じ問題）
    - pool 形式: pool に全問題、per_test に1回あたりの難易度ごとの問題数。参加者ごとに test1・test2 へ
      重ならないように割り当てる（pool_selection）"""
    data, digest = _read(path)
    if not data.get("version"):
        raise ItemFileError(f"{path}: version がありません")
    seen = set()
    if "pool" in data:
        pool = data.get("pool")
        if not isinstance(pool, list) or not pool:
            raise ItemFileError(f"{path}: pool に問題がありません")
        for it in pool:
            _check_test_item(path, it, seen)
        per_test = data.get("per_test") or {}
        if (set(per_test) - set(DIFFICULTIES) or not per_test
                or any(not isinstance(k, int) or k < 0 for k in per_test.values()) or not sum(per_test.values())):
            raise ItemFileError(f"{path}: per_test は {{\"低\": 3, \"中\": 3, \"高\": 3}} の形にしてください")
        for d, k in per_test.items():
            n = sum(it["difficulty"] == d for it in pool)
            if n < k * len(TEST_NAMES):
                raise ItemFileError(f"{path}: 難易度「{d}」の問題が {n} 問しかありません"
                                    f"（{len(TEST_NAMES)} 回 × {k} 問 = {k * len(TEST_NAMES)} 問が必要）")
        return {**data, "sha256": digest}
    tests = data.get("tests") or {}
    for name in TEST_NAMES:
        items = tests.get(name)
        if not isinstance(items, list) or not items:
            raise ItemFileError(f"{path}: tests.{name} に問題がありません")
        for it in items:
            _check_test_item(path, it, seen)
    return {**data, "sha256": digest}


def load_survey_items(path: str) -> dict:
    data, digest = _read(path)
    if not data.get("version"):
        raise ItemFileError(f"{path}: version がありません")
    items = data.get("items")
    if not isinstance(items, list) or not items:
        raise ItemFileError(f"{path}: items がありません")
    seen = set()
    for it in items:
        iid = it.get("id")
        if not iid or iid in seen:
            raise ItemFileError(f"{path}: id が空または重複しています ({iid})")
        seen.add(iid)
        if it.get("type") not in SURVEY_TYPES:
            raise ItemFileError(f"{path}: {iid} の type は {SURVEY_TYPES} のいずれかにしてください")
        if it["type"] == "likert" and len(it.get("labels") or []) < 2:
            raise ItemFileError(f"{path}: {iid} の labels（尺度の文言）が足りません")
        if it["type"] == "choice" and len(it.get("options") or []) < 2:
            raise ItemFileError(f"{path}: {iid} の options が足りません")
    return {**data, "sha256": digest}


def pool_selection(test_items: dict, seed: str) -> dict[str, list[dict]]:
    """pool 形式: 難易度ごとにプールを並べ替え、先頭から test1・test2 へ per_test 問ずつ割り当てる。
    test1 と test2 で同じ問題は出ない。同じ参加者（seed）なら何度呼んでも同じ割り当てになる"""
    rng = random.Random(f"{seed}:pool")
    out = {name: [] for name in TEST_NAMES}
    for d in DIFFICULTIES:
        k = test_items["per_test"].get(d, 0)
        group = sorted((it for it in test_items["pool"] if it["difficulty"] == d), key=lambda it: it["id"])
        rng.shuffle(group)
        for i, name in enumerate(TEST_NAMES):
            out[name] += group[i * k:(i + 1) * k]
    return out


def test_count(test_items: dict) -> int:
    """1回のテストの問題数"""
    if "pool" in test_items:
        return sum(test_items["per_test"].values())
    return len(test_items["tests"][TEST_NAMES[0]])


def ordered_test_items(test_items: dict, name: str, seed: str) -> list[dict]:
    """参加者ごとにランダムな出題順。同じ参加者なら再読み込みしても同じ順になる"""
    if "pool" in test_items:
        items = list(pool_selection(test_items, seed)[name])
    else:
        items = list(test_items["tests"][name])
    random.Random(f"{seed}:{name}").shuffle(items)
    return items


def public_test_items(items: list[dict]) -> list[dict]:
    """参加者に送る形（正解・難易度は含めない）"""
    return [{"id": it["id"], "question": it["question"], "options": it["options"]} for it in items]


def public_survey_items(items: list[dict]) -> list[dict]:
    """参加者に送る形（source・dummy など実験者用の情報は含めない。聞きたい項目とダミー項目を区別できないようにする）"""
    keys = ("id", "type", "required", "text", "labels", "options")
    return [{k: it[k] for k in keys if k in it} for it in items]


def score_answer(selected: list[int], correct: list[int], n_options: int = 4) -> tuple[bool, float]:
    """exact: 選んだ集合が正解と完全一致。partial: 各選択肢の正誤判断が合っていた割合"""
    s, c = set(selected), set(correct)
    exact = s == c
    partial = sum((i in s) == (i in c) for i in range(n_options)) / n_options
    return exact, partial
