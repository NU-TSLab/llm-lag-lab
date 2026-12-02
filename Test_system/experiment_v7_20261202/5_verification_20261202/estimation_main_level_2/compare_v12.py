"""v12 の推定（main_level_2 と同じ方式 ＋ 11/9 の辞書・例文 ＋ 基準の計算）を、compare.jsonl と同じ質問で行う（2026-12-02c）
- LLM は使わない。compare.jsonl の質問（確認用 100 問 ＋ 11/19 の参加者の質問 166 件）を読み、compare_v12.jsonl に 1 問 1 行で書く
- 使い方（Test_system で）：../rakuten-env/bin/python experiment_v7_20261202/5_verification_20261202/estimation_main_level_2/compare_v12.py"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V7 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(V7, "2_model_server"))
sys.path.insert(0, os.path.dirname(os.path.dirname(V7)))  # LLM_Main（specialized_utils・embedding_utils）
os.chdir(os.path.dirname(os.path.dirname(V7)))  # model_server と同じ作業ディレクトリ（GiNZA の辞書などの相対パス）
from dotenv import load_dotenv  # noqa: E402
load_dotenv(".env", override=True)

import estimation_main_level_2 as ml2  # noqa: E402
import estimation_trace as et  # noqa: E402
from embedding_utils import PlamoEmbedder  # noqa: E402

import spacy  # noqa: E402

_load, _cache = spacy.load, {}
spacy.load = lambda name, *a, **k: _cache.setdefault(name, _load(name))  # model_server と同じく GiNZA を使い回す

emb = PlamoEmbedder()
data = ml2.DataV2(emb)
rows = [json.loads(l) for l in open(os.path.join(HERE, "compare.jsonl"), encoding="utf-8")]
with open(os.path.join(HERE, "compare_v12.jsonl"), "w", encoding="utf-8") as f:
    for i, r in enumerate(rows, 1):
        e = ml2.estimate(r["text"], None, embedder=emb, db_url=None, data=data, integrate="rule")
        tr = e["trace"]
        f.write(json.dumps({"set": r["set"], "expected": r["expected"], "text": r["text"],
                            "v12": {"level": e["comprehension"], "sentence": e["sentence_score"], "vocab": e["vocab_score"],
                                    "rule_weighted": tr["classification"]["reference"]["weighted_rule"],
                                    "terms": [(t["term"], t.get("value"), t.get("result"), t.get("matched")) for t in tr["specialized"]["terms"]],
                                    "neighbors": [(n["difficulty"], n["similarity"], n["text"]) for n in tr["sentence"]["neighbors"]],
                                    "times": tr["times_sec"]}}, ensure_ascii=False) + "\n")
        f.flush()
        print(f"{i}/{len(rows)} [{r['set']} {r['expected']}] v10 {r['current']['level']} / v11 {r['ml2']['level']} / v12 {e['comprehension']}  {r['text'][:40]}", flush=True)
