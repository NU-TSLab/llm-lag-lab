# ▶️ analysis_v2/export_coding_sheet.py
# - 発話の種類を人が判定するためのシート（CSV）を作る（2026-11-12）。DB は読み取りだけ
# - 判定する人には条件（推定あり・なし）と参加者が分からないようにする：行の順番を混ぜ、条件・参加者は別のファイル（coding_key.csv）にだけ書く
#   LLM の判定もシートには載せない（人の判定が LLM に引きずられないように）
# - 出力（analysis_v2/out/coding/）
#   coding_sheet_A.csv・coding_sheet_B.csv … 判定する人ごとのシート（同じ行・同じ順番）。label 列に new / term / rephrase / deepen / other を書く
#   coding_key.csv … row_id と発話（exchange_id）・参加者・条件・質問の時間・何番目の発話かの対応
# - 判定のしかたは analysis_v2/README.md の「発話の種類の判定基準」
# - 使い方: ../rakuten-env/bin/python analysis_v2/export_coding_sheet.py [--db instance_v2/experiment.db] [--coders A B]

import argparse
import os
import random

import common

SEED = "coding-2026-11-12"


def main():
    ap = common.db_arg(argparse.ArgumentParser())
    ap.add_argument("--coders", nargs="+", default=["A", "B"], help="判定する人の記号（人数分のシートを作る）")
    ap.add_argument("--force", action="store_true", help="すでにシートがあっても作り直す（記入済みのシートを消さないよう既定では止める）")
    args = ap.parse_args()
    conn = common.connect(args.db)
    rows, key = [], []
    for p in common.select(conn, args):
        exs = common.with_prev(common.exchanges(conn, p["id"]), p["config"].get("carry_history_to_chat2", False))
        for e in exs:
            rows.append({"exchange_id": e["id"], "participant_id": p["id"], "condition": p["condition"], "phase": e["phase"],
                         "turn_no": e["turn_no"], "prev_assistant": e["prev_assistant"], "user_text": e["user_text"]})
    random.Random(SEED).shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["row_id"] = f"R{i:04d}"
        key.append({k: r[k] for k in ("row_id", "exchange_id", "participant_id", "condition", "phase", "turn_no")})
    sheet_fields = ["row_id", "prev_assistant", "user_text", "label", "memo"]
    for c in args.coders:
        path = os.path.join(common.CODING, f"coding_sheet_{c}.csv")
        if os.path.exists(path) and not args.force:
            raise SystemExit(f"{path} がすでにあります（記入済みなら消さないでください。作り直すときは --force）")
        common.write_csv(path, [{**r, "label": "", "memo": ""} for r in rows], sheet_fields)
        print(f"✅ {path}（{len(rows)} 行）")
    common.write_csv(os.path.join(common.CODING, "coding_key.csv"), key)
    print(f"✅ {os.path.join(common.CODING, 'coding_key.csv')}（判定する人には渡さない）")


if __name__ == "__main__":
    main()
