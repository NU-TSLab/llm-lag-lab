"""④ 一度出てきた語・意味を尋ねている語を文章難易度からも伏せる（model_server_v13 / estimation_mask.py）と、推定がどう変わるか（2026-12-03）
- 推定だけを手元で計算する（LLM・サーバーは使わない）。1 回の計算で v12（伏せない）と v13（伏せる）の両方が分かる
  （専門語彙難易度は同じ。文章難易度だけが「伏せる前」と「伏せた後」で変わる）
- 質問のまとまり：
  pilot    12/02 のエージェント 10 人の発話 269 件。seen_history はアプリと同じ（その参加者のそれまでの成功した全発話）
  p1119    11/19 の実験（app_v6）の本番参加者の発話。seen_history は同じ作り方（instance_v6/experiment.db を読むだけで開く）
  single   12/02 の単発の質問 38 問（履歴なし。想定の理解度つき）
  check    確認用の質問 100 問（20261109_verification、履歴なし。想定の理解度つき）
- 使い方（Test_system で）：../rakuten-env/bin/python experiment_v7_20261202/6_pilot_20261202/4_mask_check/compare_mask.py
  出力：同じフォルダの compare_mask.jsonl（1 問 1 行）"""
import json
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(HERE)
V7 = os.path.dirname(PILOT)
TS = os.path.dirname(V7)
sys.path.insert(0, os.path.join(V7, "2_model_server"))
sys.path.insert(0, TS)
sys.path.insert(0, os.path.dirname(TS))
os.chdir(os.path.dirname(TS))  # model_server と同じ作業ディレクトリ
from dotenv import load_dotenv  # noqa: E402
load_dotenv(".env", override=True)

import estimation_main_level_2 as ml2  # noqa: E402
import estimation_mask  # noqa: E402
from embedding_utils import PlamoEmbedder  # noqa: E402
import spacy  # noqa: E402

_load, _cache = spacy.load, {}
spacy.load = lambda name, *a, **k: _cache.setdefault(name, _load(name))


def from_db(path, set_name, where=""):
    c = sqlite3.connect(f"file:{path}?immutable=1", uri=True)
    out = []
    for pid, code, cond in c.execute(f"SELECT id, code, condition FROM participants {where} ORDER BY id").fetchall():
        seen = []
        for uid, q, a, rec in c.execute("SELECT id, user_text, assistant_text, comprehension FROM exchanges "
                                        "WHERE participant_id = ? AND status = 'ok' ORDER BY id", (pid,)).fetchall():
            out.append({"set": set_name, "who": code, "condition": cond, "text": q, "history": seen + [{"role": "user", "content": q}],
                        "recorded": rec})
            seen = seen + [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return out


def main():
    items = from_db(os.path.join(PILOT, "3_agents", "pilot.db"), "pilot")
    items += from_db(os.path.join(TS, "instance_v6", "experiment.db"), "p1119", "WHERE is_test = 0")
    for l in open(os.path.join(PILOT, "1_single_shot", "single.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if r["condition"] == "with":
            items.append({"set": "single", "id": r["id"], "expected": r["expected"], "text": r["q"], "history": None,
                          "recorded": r["est"]["level"]})
    check = json.load(open(os.path.join(os.path.dirname(TS), "20261109_verification", "data", "check_questions.json"), encoding="utf-8"))
    for lv in ("低", "中", "高"):
        items += [{"set": "check", "expected": lv, "text": q, "history": None} for q in check[lv]]
    emb = PlamoEmbedder()
    data = ml2.DataV2(emb)
    with open(os.path.join(HERE, "compare_mask.jsonl"), "w", encoding="utf-8") as f:
        for i, it in enumerate(items, 1):
            e = estimation_mask.estimate(it["text"], it["history"], embedder=emb, data=data)
            m = e["trace"]["sentence"]["mask"]
            s0, v = m["score_without_mask"], e["vocab_score"]
            row = {k: it.get(k) for k in ("set", "id", "who", "condition", "expected", "recorded", "text")}
            row.update(v12={"level": ml2.classify_rule(s0, v)[0], "sentence": s0, "vocab": v},
                       v13={"level": e["comprehension"], "sentence": e["sentence_score"], "vocab": v},
                       masked=m["masked_input"], replaced=m["replaced"],
                       neighbors=[(n["difficulty"], n["text"]) for n in e["trace"]["sentence"]["neighbors"]])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0 or row["v12"]["level"] != row["v13"]["level"]:
                print(f"{i}/{len(items)} [{row['set']}] {row['v12']['level']}→{row['v13']['level']} "
                      f"文章 {s0:.2f}→{e['sentence_score']:.2f}  {it['text'][:40]}  ⇒ {m['masked_input'][:40]}", flush=True)


if __name__ == "__main__":
    main()
