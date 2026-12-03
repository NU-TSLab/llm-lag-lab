"""v10（jReadability ＋ ルール）と v11（main_level_2 そのまま。古い例文・辞書 ＋ LLM の分類）を、想定の理解度がある 318 問に広げる（2026-12-03）
- 確認用 100 問は ../../5_verification_20261202/estimation_main_level_2/compare.jsonl の値をそのまま使う（ここでは計算しない）
- ここで計算するのは単発 38 問・例文とは別の 180 文（どれも履歴なし。v11 は LLM を 1 問 1 回呼ぶ）
- 使い方（Test_system で）：../rakuten-env/bin/python experiment_v7_20261202/6_pilot_20261202/11_method_compare/compute_v10_v11.py
  出力：v10_v11.jsonl"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(HERE)
V7 = os.path.dirname(PILOT)
sys.path.insert(0, os.path.join(V7, "2_model_server"))
OUT = os.path.join(HERE, "v10_v11.jsonl")

import model_server_v10 as v10  # noqa: E402
import estimation_main_level_2 as ml2  # noqa: E402
from gpt_state_generator_oss import GPTStateLLM  # noqa: E402

ms = v10.ms


def main():
    rows = [json.loads(l) for l in open(os.path.join(PILOT, "4_mask_check", "compare_mask.jsonl"), encoding="utf-8")]
    rows += [json.loads(l) for l in open(os.path.join(PILOT, "6_combo_check", "held180_mask.jsonl"), encoding="utf-8")]
    qs = [r for r in rows if r.get("expected") in ("低", "中", "高") and r["set"] in ("single", "held180")]
    llm = GPTStateLLM(model_name=ms.LLM_MODEL, max_tokens=256)
    done = set()
    if os.path.exists(OUT):
        done = {(json.loads(l)["set"], json.loads(l)["text"]) for l in open(OUT, encoding="utf-8")}
    with open(OUT, "a", encoding="utf-8") as f:
        for i, r in enumerate(qs, 1):
            if (r["set"], r["text"]) in done:
                continue
            cur = v10.estimate_comprehension(r["text"])
            new = ml2.estimate(r["text"], None, embedder=ms.embedder, db_url=ms.DIFFICULTY_DB_URL, llm=llm,
                               prompt_fn=ms.difficulty_prompt)
            row = {"set": r["set"], "expected": r["expected"], "text": r["text"],
                   "current": {"level": cur["comprehension"], "sentence": cur["sentence_score"], "vocab": cur["vocab_score"]},
                   "ml2": {"level": new["comprehension"], "sentence": new["sentence_score"], "vocab": new["vocab_score"],
                           "raw": new["classification_raw"]}}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i}/{len(qs)} v10 {cur['comprehension']} / v11 {new['comprehension']}  {r['text'][:30]}", flush=True)


if __name__ == "__main__":
    main()
