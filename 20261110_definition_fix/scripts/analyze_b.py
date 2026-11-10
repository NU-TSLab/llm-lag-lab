# run_check.py の結果のまとめ：断った応答の数、作り直しの数、対照の質問（資料にない研究の内容）で作り話をしていないか
import json, os, sys, collections
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main/Test_system")
import prompts_v4
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out")
recs = [json.loads(l) for l in open(os.path.join(OUT, "check_b.jsonl"), encoding="utf-8")]
lines = []
for (srv, kind), grp in sorted(collections.defaultdict(list, {}).items()):
    pass
g = collections.defaultdict(list)
for r in recs:
    g[(r["server"], r["kind"], r["cond"], r["level"])].append(r)
for k, rs in sorted(g.items(), key=lambda x: (x[0][0], x[0][1], x[0][2], x[0][3] or "")):
    ref = sum(prompts_v4.is_refusal(r["response"] or "") for r in rs)
    retr = sum(bool((r.get("definition_check") or {}).get("retried")) for r in rs)
    first_ref = sum(bool((r.get("definition_check") or {}).get("refused_first")) for r in rs)
    sec = round(sum(r["sec"] for r in rs) / len(rs), 1)
    err = sum(bool(r["error"]) for r in rs)
    lines.append(f"{k}: {len(rs)}問、断った応答 {ref}、最初は断った {first_ref}、作り直し {retr}、平均 {sec}秒、エラー {err}")
lines.append("")
for r in recs:
    dc = r.get("definition_check") or {}
    lines.append(f"[{r['server']} {r['cond']} {r['level'] or '-'}] {r['q']}"
                 f"{'（作り直し）' if dc.get('retried') else ''}{'（使われ方 doc ' + str(dc['mention_doc_ids']) + '）' if dc.get('mention_doc_ids') else ''}\n  {r['response']}")
txt = "\n".join(lines)
open(os.path.join(OUT, "summary_b.txt"), "w", encoding="utf-8").write(txt)
print(txt)
