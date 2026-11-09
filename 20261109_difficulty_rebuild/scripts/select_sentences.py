# 候補文を jReadability で判定し、例文を選ぶ
# 採用条件：長さが MAX_CHARS 文字以下（環境変数、既定は制限なし）／jReadability の3段階（初級=1・中級=2・上級=3）を難易度とする／境界（4.5・2.5）から 0.2 以上離れている／
#           同じ意図・同じ段階で、ほとんど同じ文（文字の bigram の Jaccard ≥ 0.6）は1つだけ
# 意図ごと・段階ごとに最大 K 文（その意図の3段階でそろえるため、いちばん少ない段階の数に合わせる）
import sys, os, json, random, collections as C
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jread
MARGIN = 0.2
MAX_CHARS = int(os.environ.get("MAX_CHARS", "9999"))   # 例文の長さの上限（実際の入力に合わせる）
def bigr(s): return {s[i:i + 2] for i in range(len(s) - 1)}
def jac(a, b):
    A, B = bigr(a), bigr(b); return len(A & B) / max(1, len(A | B))
def judge_all(cands):
    rows = []
    for c in cands:
        if c.get("error"): continue
        for want, key in ((1, "easy"), (2, "mid"), (3, "hard")):
            for t in c[key]:
                t = t.strip()
                if not t: continue
                x = jread.score(t)
                rows.append({"intent": c["intent"], "text": t, "intended": want, "jread_score": x,
                             "jread_band": jread.band(x), "difficulty": jread.level(x), "margin": jread.margin(x)})
    return rows
def select(rows, K, seed=0):
    rnd = random.Random(seed); by = C.defaultdict(list)
    for r in rows:
        if r["margin"] >= MARGIN and len(r["text"]) <= MAX_CHARS: by[(r["intent"], r["difficulty"])].append(r)
    chosen = []
    for intent in sorted({r["intent"] for r in rows}):
        pools = {lv: by[(intent, lv)][:] for lv in (1, 2, 3)}
        k = min(K, *(len(p) for p in pools.values()))
        for lv, p in pools.items():
            rnd.shuffle(p); pick = []
            for r in p:
                if len(pick) >= k: break
                if all(jac(r["text"], q["text"]) < 0.6 for q in pick): pick.append(r)
            chosen += pick
    return chosen
if __name__ == "__main__":
    cands = json.load(open(sys.argv[1], encoding="utf-8")); K = int(sys.argv[3])
    rows = judge_all(cands)
    json.dump(rows, open(sys.argv[2].replace(".json", "_all_judged.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    m = C.Counter((r["intended"], r["difficulty"]) for r in rows)
    print("候補", len(rows), "／ 狙い→jReadability:", {f"{a}→{b}": m[(a, b)] for a in (1, 2, 3) for b in (1, 2, 3)})
    print("境界から0.2未満で除外", sum(r["margin"] < MARGIN for r in rows))
    ch = select(rows, K)
    json.dump(ch, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    cnt = C.Counter(r["difficulty"] for r in ch); per = C.Counter(r["intent"] for r in ch)
    print("採用", len(ch), dict(cnt), "／ 3段階そろった意図", len(per), "／ 1段階でも0件の意図", sorted({r['intent'] for r in rows} - set(per)))
