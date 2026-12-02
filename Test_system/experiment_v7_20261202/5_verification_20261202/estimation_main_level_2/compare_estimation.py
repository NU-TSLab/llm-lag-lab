"""理解度推定の方式の比較（2026-12-02）。LLM の分類を 1 問 1 回呼ぶ（約 3 秒/問）
- 今の方式（model_server_v10：jReadability ＋ 新しい辞書 ＋ ルールで分類）と、main_level_2 の方式（estimation_main_level_2.py）を、同じ質問で推定する
- 質問：
  a. 確認用の質問 100 問（20261109_verification/data/check_questions.json。作成者が想定した理解度 低 30・中 30・高 40 つき）
  b. 11/19 の実験（app_v6）の参加者が実際に送った質問（instance_v6/experiment.db の本番参加者・成功したもの）。想定の理解度はない
     DB はコピーを読む（--db で指定。本番の DB は開かない）
- どちらも履歴なし（1 問ずつ）で推定する
- 使い方（Test_system で）：../rakuten-env/bin/python experiment_v7_20261202/5_verification_20261202/estimation_main_level_2/compare_estimation.py --db <コピーした experiment.db>
  出力：同じフォルダの compare.jsonl（1 問 1 行）"""
import argparse
import json
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V7 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(V7, "2_model_server"))

import model_server_v10 as v10  # noqa: E402
import estimation_main_level_2 as ml2  # noqa: E402
from gpt_state_generator_oss import GPTStateLLM  # noqa: E402

ms = v10.ms
CHECK = os.path.join(os.path.dirname(v10.TS), "20261109_verification", "data", "check_questions.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "compare.jsonl"))
    a = ap.parse_args()
    qs = []
    check = json.load(open(CHECK, encoding="utf-8"))
    for lv in ("低", "中", "高"):
        qs += [("check", lv, q) for q in check[lv]]
    conn = sqlite3.connect(a.db)
    qs += [("participants_1119", None, r[0]) for r in conn.execute(
        "SELECT e.user_text FROM exchanges e JOIN participants p ON p.id = e.participant_id "
        "WHERE p.is_test = 0 AND e.status = 'ok' ORDER BY e.id")]
    llm = GPTStateLLM(model_name=ms.LLM_MODEL, max_tokens=256)
    done = set()
    if os.path.exists(a.out):
        done = {(json.loads(l)["set"], json.loads(l)["text"]) for l in open(a.out, encoding="utf-8")}
    with open(a.out, "a", encoding="utf-8") as f:
        for i, (s, lv, q) in enumerate(qs, 1):
            if (s, q) in done:
                continue
            cur = v10.estimate_comprehension(q)  # 今の方式（リクエストの外なので履歴なし）
            new = ml2.estimate(q, None, embedder=ms.embedder, db_url=ms.DIFFICULTY_DB_URL, llm=llm, prompt_fn=ms.difficulty_prompt)
            tr = new["trace"]
            row = {"set": s, "expected": lv, "text": q,
                   "current": {"level": cur["comprehension"], "sentence": cur["sentence_score"], "vocab": cur["vocab_score"]},
                   "ml2": {"level": new["comprehension"], "sentence": new["sentence_score"], "vocab": new["vocab_score"],
                           "raw": new["classification_raw"], "parsed": tr["classification"]["parsed"],
                           "rule_threshold": tr["classification"]["reference"]["threshold_rule"],
                           "rule_weighted": tr["classification"]["reference"]["weighted_rule"],
                           "terms": [(t["term"], t.get("value"), t.get("result")) for t in tr["specialized"]["terms"]],
                           "neighbors": [(n["difficulty"], n["similarity"], n["text"]) for n in tr["sentence"]["neighbors"]],
                           "times": tr["times_sec"]}}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i}/{len(qs)} [{s} {lv}] 今 {cur['comprehension']} / ml2 {new['comprehension']}  {q[:40]}", flush=True)


if __name__ == "__main__":
    main()
