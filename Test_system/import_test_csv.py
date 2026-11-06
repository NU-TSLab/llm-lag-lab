# ▶️ import_test_csv.py
# - 問題選定の CSV（id,分野,難易度,問題文,A,B,C,D,正解,正解数,根拠論文,解説,選定理由）を
#   実験システムの問題ファイル（出題プール形式の JSON）に変換する。元の CSV は変更しない
# - 使い方: python import_test_csv.py <CSV> <出力 JSON> --version <版> [--per-test 3]
#   例: python import_test_csv.py ../20261103/question_selection/traffic_selected_27.csv \
#         items/test_items_traffic27.json --version traffic27-v1

import argparse
import csv
import hashlib
import json
import os

from items import DIFFICULTIES, load_test_items

LETTERS = "ABCD"


def convert(csv_path: str, version: str, per_test: int) -> dict:
    with open(csv_path, "rb") as f:
        raw = f.read()
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    pool = []
    for r in rows:
        answer = r["正解"].strip().upper()
        if not answer or any(c not in LETTERS for c in answer):
            raise ValueError(f"{r['id']}: 正解の列が A〜D ではありません ({r['正解']})")
        correct = sorted({LETTERS.index(c) for c in answer})
        if r.get("正解数") and int(r["正解数"]) != len(correct):
            raise ValueError(f"{r['id']}: 正解数（{r['正解数']}）と正解の列（{answer}）が合いません")
        pool.append({
            "id": r["id"].strip(),
            "field": r["分野"].strip(),
            "difficulty": r["難易度"].strip(),
            "question": r["問題文"].strip(),
            "options": [r[c].strip() for c in LETTERS],
            "correct": correct,
            # 以下は確認用（参加者には送らない）
            "sources": r["根拠論文"].split(),
            "explanation": r["解説"].strip(),
            "selection_reason": r.get("選定理由", "").strip(),
        })
    return {
        "version": version,
        "is_sample": False,
        "description": ("出題プール形式。参加者ごとに、難易度ごとのプールから test1・test2 へ per_test 問ずつ重ならないように"
                        "ランダムに割り当て、出題順もランダムにする（参加者のトークンで決まるため再読み込みしても同じ）。"
                        "difficulty・sources・explanation は集計・確認用で参加者には表示されない。"),
        "source_csv": {"path": os.path.relpath(csv_path), "sha256": hashlib.sha256(raw).hexdigest()[:16],
                       "rows": len(rows)},
        "per_test": {d: per_test for d in DIFFICULTIES},
        "pool": pool,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("out")
    ap.add_argument("--version", required=True)
    ap.add_argument("--per-test", type=int, default=3)
    args = ap.parse_args()
    data = convert(args.csv, args.version, args.per_test)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    loaded = load_test_items(args.out)  # 形式チェック（誤りがあれば例外）
    counts = {d: sum(it["difficulty"] == d for it in loaded["pool"]) for d in DIFFICULTIES}
    print(f"{args.out}: {len(loaded['pool'])} 問 {counts} / 1回あたり {sum(loaded['per_test'].values())} 問")


if __name__ == "__main__":
    main()
