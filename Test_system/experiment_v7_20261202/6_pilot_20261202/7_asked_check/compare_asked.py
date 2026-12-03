"""補正 a（意味を尋ねている語を文のどこからでも拾う。estimation_asked.py / model_server_v16）を足すと、推定がどう変わるか（2026-12-03）
- 比べるもの：v15 の推奨（混合 境 1.0 ＋ ④）と、それに a を足したもの（v16）。参考に 今（v12）
- 値の取り方：a で変わるのは「意味を尋ねている語」だけなので、それが a の前後で同じ発話は、前回の値（../4_mask_check/compare_mask.jsonl、
  ../6_combo_check/held180_mask.jsonl）をそのまま使い、変わる発話だけ計算し直す（履歴はアプリと同じ作り方）
- 使い方（Test_system で）：
    ../rakuten-env/bin/python experiment_v7_20261202/6_pilot_20261202/7_asked_check/compare_asked.py values  （→ recomputed.jsonl）
    python3 ... compare_asked.py report  （→ summary.txt）"""
import collections
import json
import math
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(HERE)
V7 = os.path.dirname(PILOT)
TS = os.path.dirname(V7)
L = ("低", "中", "高")


def from_db(path, set_name, where=""):
    c = sqlite3.connect(f"file:{path}?immutable=1", uri=True)
    out = []
    for pid, code, cond in c.execute(f"SELECT id, code, condition FROM participants {where} ORDER BY id").fetchall():
        seen = []
        for q, a in c.execute("SELECT user_text, assistant_text FROM exchanges WHERE participant_id = ? AND status = 'ok' ORDER BY id", (pid,)):
            out.append({"set": set_name, "who": code, "text": q, "history": seen + [{"role": "user", "content": q}]})
            seen = seen + [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return out


def old_rows():
    rows = [json.loads(l) for l in open(os.path.join(PILOT, "4_mask_check", "compare_mask.jsonl"), encoding="utf-8")]
    rows += [json.loads(l) for l in open(os.path.join(PILOT, "6_combo_check", "held180_mask.jsonl"), encoding="utf-8")]
    return rows


def values():
    sys.path[:0] = [os.path.join(V7, "2_model_server"), TS, os.path.dirname(TS)]
    os.chdir(os.path.dirname(TS))
    from dotenv import load_dotenv
    load_dotenv(".env", override=True)
    import spacy
    _load, _cache = spacy.load, {}
    spacy.load = lambda name, *a, **k: _cache.setdefault(name, _load(name))
    import estimation_main_level_2 as ml2
    import estimation_asked as ea
    from embedding_utils import PlamoEmbedder
    hist = {}
    for it in from_db(os.path.join(PILOT, "3_agents", "pilot.db"), "pilot") + \
            from_db(os.path.join(TS, "instance_v6", "experiment.db"), "p1119", "WHERE is_test = 0"):
        hist[(it["set"], it["who"], it["text"])] = it["history"]
    rows = old_rows()
    todo = [r for r in rows if ea.asked_term_joined(r["text"]) != ea._ORIG_ASKED_TERM(r["text"])]
    print(f"意味を尋ねている語が a で変わる発話 {len(todo)}/{len(rows)}", flush=True)
    ea.install()
    emb = PlamoEmbedder()
    data = ml2.DataV2(emb)
    with open(os.path.join(HERE, "recomputed.jsonl"), "w", encoding="utf-8") as f:
        for r in todo:
            h = hist[(r["set"], r["who"], r["text"])] if r["set"] in ("pilot", "p1119") else None
            e = ea.estimate(r["text"], h, embedder=emb, data=data)
            m = e["trace"]["sentence"]["mask"]
            assert abs(m["score_without_mask"] - r["v12"]["sentence"]) < 1e-9, r["text"]  # 伏せる前の文章難易度は同じはず
            out = {k: r.get(k) for k in ("set", "id", "who", "condition", "expected", "text")}
            out.update(v16={"sentence": e["sentence_score"], "vocab": e["vocab_score"]}, asked=m["asked_terms"],
                       asked_before=m["asked_term_before_a"], masked=m["masked_input"], replaced=m["replaced"],
                       excluded=[x["term"] for x in e["trace"]["specialized"]["context"]["excluded"]])
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            print(f"[{r['set']}] 文章 {r['v13']['sentence']:.1f}→{out['v16']['sentence']:.1f} 専門 {r['v12']['vocab']:.1f}→{out['v16']['vocab']:.1f}"
                  f" {m['asked_terms']} 「{m['masked_input'][:40]}」", flush=True)


def threshold(s, v):
    return "低" if s <= 1.5 and v <= 1 else ("高" if s > 2.4 or v >= 2 else "中")


def mixed(s, v):
    return "高" if s > 2.4 or v >= 2 else ("低" if round(0.6 * s + 0.4 * v, 3) <= 1.0 else "中")


def exact_p(a, b):
    x = sum(1 for p, q in zip(a, b) if p and not q)
    y = sum(1 for p, q in zip(a, b) if q and not p)
    n = x + y
    return x, y, 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def dist(lv):
    c, n = collections.Counter(lv), len(lv) or 1
    return "・".join(f"{x}{c[x] * 100 / n:.0f}%" for x in L) + f"（{c['低']}・{c['中']}・{c['高']}）"


def report():
    rows = old_rows()
    new = {(r["set"], r["who"], r["text"]): r for r in map(json.loads, open(os.path.join(HERE, "recomputed.jsonl"), encoding="utf-8"))}
    for r in rows:
        n = new.get((r["set"], r.get("who"), r["text"]))
        r["v16"] = n["v16"] if n else {"sentence": r["v13"]["sentence"], "vocab": r["v12"]["vocab"]}
        r["re"] = n
    lv = {"v12": lambda r: threshold(r["v12"]["sentence"], r["v12"]["vocab"]),
          "v15": lambda r: mixed(r["v13"]["sentence"], r["v12"]["vocab"]),
          "v16": lambda r: mixed(r["v16"]["sentence"], r["v16"]["vocab"])}
    names = {"v12": "今（v12）", "v15": "v15 混合 境1.0＋④", "v16": "v16 ＝ v15＋a"}
    out = []
    p = out.append
    p(f"a で計算し直した発話 {len(new)} 件（意味を尋ねている語が a の前後で変わったもの）\n")
    for s, name in (("single", "単発の質問 38 問"), ("check", "確認用の質問 100 問"), ("held180", "例文とは別の 180 文")):
        rs = [r for r in rows if r["set"] == s]
        tot = collections.Counter(r["expected"] for r in rs)
        p(f"■ {name}（計算し直した {sum(1 for r in rs if r['re'])} 件）")
        hits = {}
        for k in ("v12", "v15", "v16"):
            hit = [lv[k](r) == r["expected"] for r in rs]
            hits[k] = hit
            h = collections.Counter(r["expected"] for x, r in zip(hit, rs) if x)
            line = f"  {names[k]:18s} 一致 {sum(hit):3d}/{len(rs)}（低 {h['低']}/{tot['低']}・中 {h['中']}/{tot['中']}・高 {h['高']}/{tot['高']}）"
            if k == "v16":
                x, y, pv = exact_p(hits["v15"], hit)
                line += f"  ［v15 との差 {y - x:+d}、p = {pv:.3f}］"
            p(line)
        for r in rs:
            if lv["v15"](r) != lv["v16"](r):
                p(f"    変化 {lv['v15'](r)}→{lv['v16'](r)}（想定 {r['expected']}）「{r['text'][:50]}」")
        p("")
    for s, name in (("pilot", "12/02 エージェント 269 件"), ("p1119", "11/19 本番参加者 166 件")):
        rs = [r for r in rows if r["set"] == s]
        p(f"■ {name}（計算し直した {sum(1 for r in rs if r['re'])} 件）")
        for k in ("v12", "v15", "v16"):
            p(f"  {names[k]:18s} 全体 {dist([lv[k](r) for r in rs])}　推定あり {dist([lv[k](r) for r in rs if r['condition'] == 'with'])}")
        ch = [r for r in rs if lv["v15"](r) != lv["v16"](r)]
        p(f"  v15 → v16 で推定が変わった発話 {len(ch)} 件：" + "、".join(f"{k} {v}" for k, v in collections.Counter(f"{lv['v15'](r)}→{lv['v16'](r)}" for r in ch).most_common()))
        for r in rs:
            if r["re"]:
                a, b = lv["v15"](r), lv["v16"](r)
                p(f"    {'★' if a != b else '・'} {a}→{b} 文章 {r['v13']['sentence']:.1f}→{r['v16']['sentence']:.1f} 専門 {r['v12']['vocab']:.1f}→{r['v16']['vocab']:.1f}"
                  f" 拾った語 {r['re']['asked']}（a の前 {r['re']['asked_before']}） 伏せた {r['re']['replaced']}\n        「{r['text'][:60]}」")
        p("")
    rs = [r for r in rows if r["set"] == "pilot"]
    hi15 = [r for r in rs if lv["v15"](r) == "高"]
    p(f"■ エージェント：v15 で「高」の {len(hi15)} 件のうち、v16 でも「高」 {sum(1 for r in hi15 if lv['v16'](r) == '高')} 件")
    text = "\n".join(out)
    open(os.path.join(HERE, "summary.txt"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    {"values": values, "report": report}[sys.argv[1]]()
