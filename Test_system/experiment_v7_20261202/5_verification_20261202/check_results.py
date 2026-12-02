"""（prompt_v6_test_20261201/check_results.py のコピー。model_server_v10・prompts_v7 用）
results.jsonl を自動で点検する（読むだけ。資料のデータベースも読み取り専用）。
- 範囲外の一文で答えたか／「資料には書かれていません」を使ったか
- 答えの数値が、使われた資料・研究の一覧・質問のどこかに書かれているか（書かれていない数値を一覧にする）
- 指示文の漏れ（［根拠の決まり］などの見出しが答えに出ていないか）
- 専門用語の数（100字あたり。理解度推定の辞書で難易度2以上）
- エラー・作り直し
出力：check.json、answers.md（全回答の一覧）"""
import json, os, re, sys, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(os.path.dirname(HERE))  # …/Test_system
sys.path.insert(0, TS); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "2_model_server"))
import psycopg2
from dotenv import load_dotenv
import estimation_v2
import prompts_v7 as p7

load_dotenv(os.path.join(os.path.dirname(TS), ".env"), override=True)
cfg = json.load(open(os.path.join(TS, "model_config.json"), encoding="utf-8"))
R = [json.loads(l) for l in open(os.path.join(HERE, "results.jsonl"), encoding="utf-8")]
ids = sorted({d["doc_id"] for r in R for d in (r["result"].get("retrieved") or []) if d.get("used") and d.get("doc_id") is not None})
con = psycopg2.connect(os.environ["PGVECTOR_CONNECTION_STRING"].rsplit("/", 1)[0] + "/" + cfg["rag_db"]); con.set_session(readonly=True)
cur = con.cursor(); cur.execute("SELECT id, content FROM documents WHERE id = ANY(%s)", (ids,)); DOC = dict(cur.fetchall()); con.close()

scorer = estimation_v2.VocabScorer.__new__(estimation_v2.VocabScorer)
scorer.level = {r["term"]: int(r["level"]) for r in json.load(open(os.path.join(estimation_v2.DATA_DIR, "new_technical_terms.json"), encoding="utf-8"))}


def terms100(t):
    if not t:
        return None
    n = sum(1 for i in scorer.extract(t)["items"] if i["kind"] == "dict" and scorer.level[i["term"]] >= 2)
    return round(100 * n / len(t), 2)


def norm(s):
    return unicodedata.normalize("NFKC", s or "").replace(",", "").replace(" ", "")


NUM = re.compile(r"\d+(?:\.\d+)?")
OOS = "お答えできません"
NOTW = "資料には書かれていません"
LEAK = ("［根拠の決まり］", "［答えられる範囲］", "［答え方の追加の規則］", "［ユーザーに合わせた説明の難しさ］", "推定されています")
rows = []
for r in R:
    x = r["result"]; a = x.get("response") or ""
    used = [d["doc_id"] for d in (x.get("retrieved") or []) if d.get("used") and d.get("doc_id") in DOC]
    src = norm("\n".join(DOC[i] for i in used) + p7.COMMON_SYSTEM_V7 + r["q"])
    nums = [n for n in NUM.findall(norm(a)) if n not in src]
    rows.append({"id": r["id"], "turn": r.get("turn", 1), "cond": r["condition"], "cat": r["cat"], "expect": r["expect"], "q": r["q"],
                 "level": x.get("comprehension"), "error": r["error"], "sec": r["sec"],
                 "out_of_scope_sentence": OOS in a, "exact_sentence": a.strip() == p7.OUT_OF_SCOPE_SENTENCE,
                 "not_written": NOTW in a, "unsupported_numbers": nums, "leak": [k for k in LEAK if k in a],
                 "refused_first": (x.get("v10_check") or {}).get("refused_first"), "retried": bool((x.get("v10_check") or {}).get("refusal_retried") or (x.get("v10_check") or {}).get("number_retried")), "v10_check": {k: v for k, v in (x.get("v10_check") or {}).items() if not k.endswith("response")},
                 "chars": len(a), "terms100": terms100(a), "answer": a})
json.dump(rows, open(os.path.join(HERE, "check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
with open(os.path.join(HERE, "answers.md"), "w", encoding="utf-8") as f:
    for w in rows:
        f.write(f"## {w['id']}-{w['turn']} {w['cond']} 推定={w['level']} 範囲外={w['out_of_scope_sentence']} 書かれていない={w['not_written']} "
                f"根拠なし数値={w['unsupported_numbers']} 作り直し={w['retried']} 漏れ={w['leak']} 専門語={w['terms100']} {w['sec']}秒 err={w['error']}\n"
                f"Q: {w['q']}\n期待: {w['expect']}\nA: {w['answer']}\n\n")
print("件数", len(rows), "エラー", sum(bool(w["error"]) for w in rows), "範囲外の一文", sum(w["out_of_scope_sentence"] for w in rows),
      "根拠なし数値あり", sum(bool(w["unsupported_numbers"]) for w in rows), "漏れ", sum(bool(w["leak"]) for w in rows),
      "作り直し", sum(bool(w["retried"]) for w in rows))
