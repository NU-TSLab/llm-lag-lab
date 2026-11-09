# 文章難易度の評価：従来の例文（ragdb.sentence_difficulty、読むだけ）と新しい例文を、同じ計算（L2 距離で近い5件の平均）で比べる
# 正解は入力文そのものの jReadability の段階。推定値の段階はシステムの基準（≤1.5 → 1、>2.4 → 3、ほかは 2）
import sys, os, json, csv, collections as C, numpy as np, psycopg2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main")
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
import specialized_utils as su, jread, embed_texts
from scipy.stats import spearmanr
def old_set():
    cur = psycopg2.connect(su.PGVECTOR_CONNECTION_STRING).cursor()
    cur.execute("select id, text, difficulty, vector from sentence_difficulty order by id")
    r = cur.fetchall()
    return [x[1] for x in r], np.array([x[2] for x in r]), np.array([su._parse_vector(x[3]) for x in r], dtype=np.float32)
def new_set(path):
    ex = json.load(open(path, encoding="utf-8"))
    return [x["text"] for x in ex], np.array([x["difficulty"] for x in ex]), embed_texts.embed([x["text"] for x in ex])
def knn(V, D, Q, k=5, exclude_self=False):
    d = np.linalg.norm(Q[:, None, :] - V[None, :, :], axis=2)
    if exclude_self: np.fill_diagonal(d, np.inf)
    idx = np.argsort(d, axis=1)[:, :k]
    return D[idx].mean(axis=1), idx
lvl = lambda s: np.where(s <= 1.5, 1, np.where(s > 2.4, 3, 2))
def report(name, score, truth_level, truth_score, idx, n_ex):
    agree = (lvl(score) == truth_level).mean()
    rho = spearmanr(score, -truth_score).correlation
    cites = C.Counter(idx.ravel().tolist()); top = cites.most_common(1)[0][1] / idx.size
    by = {lv: round(float(score[truth_level == lv].mean()), 2) for lv in (1, 2, 3) if (truth_level == lv).any()}
    return {"set": name, "n": len(score), "agree_3level": round(float(agree), 3), "spearman_vs_jread": round(float(rho), 3),
            "mean_score_by_true_level": by, "score_range": [round(float(score.min()), 2), round(float(score.max()), 2)],
            "share_1.5-2.4": round(float(((score > 1.5) & (score <= 2.4)).mean()), 3),
            "most_cited_share": round(float(top), 3), "examples_never_cited": n_ex - len(cites)}
if __name__ == "__main__":
    new_path = sys.argv[1]
    sets = {"従来（75件）": old_set(), "新しい例文": new_set(new_path)}
    inputs = {}
    u = list(csv.DictReader(open("out/user_inputs_jreadability.csv", encoding="utf-8-sig")))
    inputs["実験の入力39件"] = [r["user_text"] for r in u]
    if os.path.exists("out/sentence_test_all_judged.json"):
        inputs["評価用の質問"] = [r["text"] for r in json.load(open("out/sentence_test_all_judged.json", encoding="utf-8"))]
    results = []
    for iname, texts in inputs.items():
        Q = embed_texts.embed(texts); ts = np.array([jread.score(t) for t in texts]); tl = np.array([jread.level(x) for x in ts])
        for sname, (T, D, V) in sets.items():
            s, idx = knn(V, D, Q); results.append({"inputs": iname, **report(sname, s, tl, ts, idx, len(T))})
    for sname, (T, D, V) in sets.items():   # 一つ抜き（例文の中だけで）
        s, idx = knn(V, D, V, exclude_self=True)
        ts = np.array([jread.score(t) for t in T])
        results.append({"inputs": "一つ抜き（例文どうし）", **report(sname, s, D, ts, idx, len(T))})
    json.dump(results, open("out/eval_sentence.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r in results: print(r)
