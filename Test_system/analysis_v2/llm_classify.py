# ▶️ analysis_v2/llm_classify.py
# - 発話の種類を LLM で判定する（2026-11-12）。判定の文言は turn_analysis.py の TURN_TYPE_PROMPT（管理画面の「対話の分析」と同じ）
#   モデルサーバーの /analyze_turn に、ユーザの発話と直前の応答だけを送る（応答文は送らないので、埋め込み・ロックは使わない）
# - 結果は analysis_v2/out/coding/llm_labels.csv に書く（実験の DB には書かない）。途中で止めても、続きから再開できる
# - LLM を使うので、実験をしていない時間に実行する。チャット中の参加者がいるときは止まる（--force で無視）
# - 先に export_coding_sheet.py を実行しておく（coding_key.csv の row_id を使う）
# - 使い方: ../rakuten-env/bin/python analysis_v2/llm_classify.py --url http://127.0.0.1:3101 [--db instance_v2/experiment.db]

import argparse
import json
import os
import urllib.request

import common

OUT_PATH = os.path.join(common.CODING, "llm_labels.csv")
FIELDS = ["row_id", "exchange_id", "label", "raw", "error"]


def post(url: str, body: dict, timeout=300) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/analyze_turn", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=common.DEFAULT_DB)
    ap.add_argument("--url", required=True, help="モデルサーバー（例 http://127.0.0.1:3101）")
    ap.add_argument("--force", action="store_true", help="チャット中の参加者がいても実行する")
    args = ap.parse_args()
    conn = common.connect(args.db)
    busy = conn.execute("SELECT code FROM participants WHERE phase IN ('chat1','chat2') AND excluded = 0 AND is_test = 0").fetchall()
    if busy and not args.force:
        raise SystemExit(f"チャット中の参加者がいます（{', '.join(r['code'] for r in busy)}）。実験が終わってから実行してください（--force で無視）")
    key = common.read_csv(os.path.join(common.CODING, "coding_key.csv"))
    done = {r["row_id"]: r for r in common.read_csv(OUT_PATH)} if os.path.exists(OUT_PATH) else {}
    by_id = {}
    for pid in {int(k["participant_id"]) for k in key}:
        p = conn.execute("SELECT config_snapshot FROM participants WHERE id = ?", (pid,)).fetchone()
        carry = common._json(p["config_snapshot"]).get("config", {}).get("carry_history_to_chat2", False)
        for e in common.with_prev(common.exchanges(conn, pid), carry):
            by_id[str(e["id"])] = e
    rows = [done[k["row_id"]] for k in key if k["row_id"] in done and not done[k["row_id"]].get("error")]
    todo = [k for k in key if k["row_id"] not in {r["row_id"] for r in rows}]
    print(f"判定済み {len(rows)} 件、これから {len(todo)} 件")
    for i, k in enumerate(todo, 1):
        e = by_id[k["exchange_id"]]
        try:
            res = post(args.url, {"user_text": e["user_text"], "prev_assistant": e["prev_assistant"] or None})
            row = {"row_id": k["row_id"], "exchange_id": k["exchange_id"], "label": res.get("turn_type") or "",
                   "raw": res.get("turn_type_raw", ""), "error": res.get("error", "")}
        except Exception as ex:
            row = {"row_id": k["row_id"], "exchange_id": k["exchange_id"], "label": "", "raw": "", "error": f"{type(ex).__name__}: {ex}"}
        rows.append(row)
        common.write_csv(OUT_PATH, rows, FIELDS)  # 1 件ごとに保存（止めても続きから）
        print(f"[{i}/{len(todo)}] {k['row_id']} → {row['label'] or row['error']}")
    print(f"✅ {OUT_PATH}")


if __name__ == "__main__":
    main()
