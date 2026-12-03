"""③ 統合を 6:4 の加重平均にする（model_server_v14 / estimation_weighted.py）と、推定がどう変わるか（2026-12-03）
- 文章難易度・専門語彙難易度は v12 と同じなので、値は計算し直さずに使い、3 段階に分ける所だけを比べる
  - 単発 38 問・確認用 100 問・エージェント 269 件・11/19 の参加者 166 件：../4_mask_check/compare_mask.jsonl の v12 の値
    （v13 の「伏せた後の文章難易度」もあるので、③ と ④ を両方入れた場合も見る）
  - 新しく：11/9 に例文を作り直したときの、例文とは別の 180 文（20261109_difficulty_rebuild/out/sentence_test_all_judged.json。
    作成時に想定した易 60・中 60・難 60 つき。例文 341 文との重なり 0）。値はここで計算する（履歴なし）
- 比べる決め方：今（v12 の箇条書きの基準）／加重平均・低の境 1.0／1.2（＋ 0.8〜1.4 を 0.1 刻み）
- 境 1.2 は単発 38 問を見て決めたので、境の良し悪しは、境を決めるのに使っていない 確認用 100 問・180 文で見る
- 使い方（Test_system で）：
    ../rakuten-env/bin/python experiment_v7_20261202/6_pilot_20261202/5_weighted_check/compare_weighted.py values   （180 文の値。数分）
    python3 experiment_v7_20261202/6_pilot_20261202/5_weighted_check/compare_weighted.py report                       （→ summary.txt）"""
import collections
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(HERE)
V7 = os.path.dirname(PILOT)
TS = os.path.dirname(V7)
ROOT = os.path.dirname(TS)
HELD = os.path.join(ROOT, "20261109_difficulty_rebuild", "out", "sentence_test_all_judged.json")
L = ("低", "中", "高")


def values():
    sys.path.insert(0, os.path.join(V7, "2_model_server"))
    sys.path.insert(0, TS)
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    from dotenv import load_dotenv
    load_dotenv(".env", override=True)
    import spacy
    _load, _cache = spacy.load, {}
    spacy.load = lambda name, *a, **k: _cache.setdefault(name, _load(name))
    import estimation_main_level_2 as ml2
    from embedding_utils import PlamoEmbedder
    emb = PlamoEmbedder()
    data = ml2.DataV2(emb)
    with open(os.path.join(HERE, "held180.jsonl"), "w", encoding="utf-8") as f:
        for i, x in enumerate(json.load(open(HELD, encoding="utf-8")), 1):
            e = ml2.estimate(x["text"], None, embedder=emb, db_url=None, data=data, integrate="rule")
            f.write(json.dumps({"set": "held180", "expected": L[x["intended"] - 1], "judged": L[x["difficulty"] - 1], "text": x["text"],
                                "v12": {"level": e["comprehension"], "sentence": e["sentence_score"], "vocab": e["vocab_score"]}},
                               ensure_ascii=False) + "\n")
            if i % 30 == 0:
                print(f"{i}/180", flush=True)


# ---------- 決め方 ----------
def threshold(s, v):
    return "低" if s <= 1.5 and v <= 1 else ("高" if s > 2.4 or v >= 2 else "中")


def weighted(low_max):
    def f(s, v):
        w = round(0.6 * s + 0.4 * v, 3)
        return "低" if w <= low_max else ("高" if w >= 2.0 else "中")
    return f


RULES = [("今（v12：箇条書きの基準）", threshold), ("③ 加重平均・境 1.0", weighted(1.0)), ("③ 加重平均・境 1.2", weighted(1.2))]


def mcnemar(a_hit, b_hit):
    """対応のある 2 つの正誤（同じ質問）。正誤が分かれた質問だけで、両側の正確な二項検定"""
    b = sum(1 for x, y in zip(a_hit, b_hit) if x and not y)
    c = sum(1 for x, y in zip(a_hit, b_hit) if y and not x)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return b, c, min(1.0, p)


def report():
    rows = [json.loads(l) for l in open(os.path.join(PILOT, "4_mask_check", "compare_mask.jsonl"), encoding="utf-8")]
    rows += [json.loads(l) for l in open(os.path.join(HERE, "held180.jsonl"), encoding="utf-8")]
    out = []
    p = out.append

    def levels(rs, f, mask=False):
        return [f(r["v13"]["sentence"] if mask else r["v12"]["sentence"], r["v12"]["vocab"]) for r in rs]

    def dist(lv):
        c, n = collections.Counter(lv), len(lv) or 1
        return "・".join(f"{x} {c[x] * 100 / n:.0f}%" for x in L)

    # 1. 想定つきのデータ
    for s, name, tuned in (("single", "単発の質問 38 問（境 1.2 を決めるのに使った）", True),
                           ("check", "確認用の質問 100 問（境を決めるのに使っていない）", False),
                           ("held180", "例文とは別の 180 文（境を決めるのに使っていない。履歴なし）", False)):
        rs = [r for r in rows if r["set"] == s]
        p(f"■ {name}")
        tot = collections.Counter(r["expected"] for r in rs)
        base = None
        for rname, f in RULES:
            lv = levels(rs, f)
            hit = [x == r["expected"] for x, r in zip(lv, rs)]
            h = collections.Counter(r["expected"] for x, r in zip(hit, rs) if x)
            severe = sum(1 for x, r in zip(lv, rs) if {x, r["expected"]} == {"低", "高"})
            macro = sum(h[x] / tot[x] for x in L) / 3
            line = (f"  {rname:22s} 一致 {sum(hit)}/{len(rs)}（{sum(hit) * 100 / len(rs):.0f}%）"
                    f" 低 {h['低']}/{tot['低']}・中 {h['中']}/{tot['中']}・高 {h['高']}/{tot['高']}"
                    f"  3 段階の平均の当たり {macro * 100:.0f}%  低と高の取り違え {severe}")
            if base is None:
                base = hit
            else:
                b, c, pv = mcnemar(base, hit)
                line += f"  ［今との差：今だけ正解 {b}・こちらだけ正解 {c}、p = {pv:.3f}］"
            p(line)
        if s != "held180":
            for rname, f in RULES[1:]:
                lv = levels(rs, f, mask=True)
                p(f"  {rname} ＋ ④ 一致 {sum(x == r['expected'] for x, r in zip(lv, rs))}/{len(rs)}")
        if s == "held180":
            jh = sum(r["judged"] == r["expected"] for r in rs)
            p(f"  （参考）この 180 文は、作成時に想定した難しさと、あとで LLM が判定した難しさの一致が {jh}/180。想定の付け方そのものにぶれがある")
        p("  境を動かしたとき（一致した数）：" + "  ".join(
            f"{b:.1f}→{sum(weighted(b)(r['v12']['sentence'], r['v12']['vocab']) == r['expected'] for r in rs)}" for b in
            (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4)))
        p("")

    # 2. 想定のないデータ（内訳）
    import re
    ask = re.compile(r"(って|とは|というのは)(何|なに|なん)")
    for s, name in (("pilot", "12/02 エージェント 10 人（全員初学者の大学生）269 件"), ("p1119", "11/19 の本番参加者 166 件")):
        rs = [r for r in rows if r["set"] == s]
        p(f"■ {name}：推定の内訳")
        for rname, f in RULES:
            lv = levels(rs, f)
            tq = [x for x, r in zip(lv, rs) if ask.search(r["text"])]
            p(f"  {rname:22s} 全体 {dist(lv)}  ／ 推定あり {dist([x for x, r in zip(lv, rs) if r['condition'] == 'with'])}"
              f"  ／ 「〇〇って何」{len(tq)} 件 {dist(tq)}")
        lv0, lv1 = levels(rs, threshold), levels(rs, weighted(1.0))
        ch = collections.Counter(f"{a}→{b}" for a, b in zip(lv0, lv1) if a != b)
        p("  今 → 境 1.0 で変わった：" + "、".join(f"{k} {v}" for k, v in ch.most_common()))
        p("  例：")
        shown = collections.Counter()
        for a, b, r in zip(lv0, lv1, rs):
            if a != b and shown[f"{a}→{b}"] < 3:
                shown[f"{a}→{b}"] += 1
                p(f"    {a}→{b}（文章 {r['v12']['sentence']:.2f}・専門 {r['v12']['vocab']:.2f}）「{r['text'][:50]}」")
        p("")

    # 3. 「高」を落とした想定「高」の質問（境 1.0）
    p("■ 想定が「高」なのに、③ で「高」にならなかった質問（確認用 100 問・180 文。境 1.0）")
    for r in rows:
        if r["set"] in ("check", "held180") and r["expected"] == "高" and threshold(r["v12"]["sentence"], r["v12"]["vocab"]) == "高" \
                and weighted(1.0)(r["v12"]["sentence"], r["v12"]["vocab"]) != "高":
            p(f"    [{r['set']}] 文章 {r['v12']['sentence']:.2f}・専門 {r['v12']['vocab']:.2f}「{r['text'][:60]}」")
    text = "\n".join(out)
    open(os.path.join(HERE, "summary.txt"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    {"values": values, "report": report}[sys.argv[1]]()
