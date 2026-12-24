"""引っかかった組を、理由づけを長めにして 3 回ずつ判定し直す（多数決）。正答は渡さない。
使い方: python3 verify.py patch2 C01-C21,C24-Q31,..."""
import sys, json, re, importlib, pathlib, requests, concurrent.futures as cf
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "app"))
import tt_models
name = sys.argv[1]; mod = importlib.import_module(name)
import pairjudge_fmt as F
F.ITEMS = mod.ITEMS
base = tt_models.LLM("openai/gpt-oss-120b", 0.3, 8000)
RULE = ("あなたは試験問題の品質を確認する専門家です。受験者は下の2問の両方を解くことがあります。\n"
 "手順：(1) それぞれの問題を正しく解くのに必要な具体的な知識を1文ずつ書く。"
 "(2) その2つの知識が実質的に同じか（片方を理解すれば、もう片方も同じ理由で解けるか）を yes/no で判定。"
 "同じ分野・同じ用語が出てくるだけなら no。"
 "(3) 一方の問題文や選択肢の中に、もう一方の正答をほぼ教えてしまう記述があるか yes/no で判定し、yes ならその記述をそのまま引用する。\n"
 "最後の行に JSON だけ: {\"same\":\"yes/no\",\"leak\":\"yes/no\",\"quote\":\"引用またはなし\",\"why\":\"40字以内\"}\n\n")
def once(pair):
    import time
    for attempt in range(6):
        try:
            r = requests.post(base.url, headers=base.headers, timeout=300, json={"model": base.model,
        "messages": [{"role": "user", "content": RULE + F.fmt(pair[0]) + "\n\n" + F.fmt(pair[1])}],
        "temperature": 0.3, "max_tokens": 8000, "reasoning_effort": "medium"})
            r.raise_for_status()
            out = r.json()["choices"][0]["message"]["content"] or ""
            if re.findall(r"\{[^{}]*\}", out): break
        except Exception:
            pass
        time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError("6 回送っても判定が得られない")
    m = re.findall(r"\{[^{}]*\}", out)
    return json.loads(m[-1]) if m else {"same": "?", "leak": "?", "why": out[-80:]}
def judge(pair):
    res = []
    for _ in range(VOTES):
        try: res.append(once(pair))
        except Exception as e: res.append({"same": "?", "leak": "?", "why": str(e)[:60]})
    return pair, res
VOTES = int(sys.argv[3]) if len(sys.argv) > 3 else 3
arg = sys.argv[2]
pairs = [tuple(p.split("-")) for p in (open(arg[1:]).read().split() if arg.startswith("@") else arg.split(","))]
with cf.ThreadPoolExecutor(3) as ex:
    for pair, res in ex.map(judge, pairs):
        s = sum(r.get("same") == "yes" for r in res); l = sum(r.get("leak") == "yes" for r in res)
        bad = sum(r.get("same") not in ("yes", "no") for r in res)
        need = (VOTES + 1) // 2 if VOTES > 1 else 1
        mark = "ERR" if bad * 2 > VOTES or (VOTES == 1 and bad) else ("DUP" if s >= need or l >= need else "ok ")
        print(f"{mark} {pair[0]}-{pair[1]} same={s}/{VOTES} leak={l}/{VOTES} | " + " / ".join(r.get("why", "") for r in res))
        for r in res:
            if r.get("leak") == "yes": print("     quote:", r.get("quote", "")[:120])
