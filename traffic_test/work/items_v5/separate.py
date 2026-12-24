"""2 問を別々に LLM に見せて「解くのに必要な知識」と答えを書かせ、最後にその 2 つの知識だけを比べさせる（2 問を並べると混ざる判定への対策）。
使い方: python3 separate.py patch3 C02-C05 [回数]"""
import sys, re, json, requests, pathlib, importlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "app"))
import tt_models, pairjudge_fmt as F
F.ITEMS = importlib.import_module(sys.argv[1]).ITEMS
a, b = sys.argv[2].split("-"); R = int(sys.argv[3]) if len(sys.argv) > 3 else 3
L = tt_models.LLM("openai/gpt-oss-120b", 0.3, 8000)
def ask(text):
    for _ in range(5):
        try:
            r = requests.post(L.url, headers=L.headers, timeout=300, json={"model": L.model, "messages": [{"role": "user", "content": text}],
                              "temperature": 0.3, "max_tokens": 8000, "reasoning_effort": "medium"})
            r.raise_for_status(); out = r.json()["choices"][0]["message"]["content"]
            if out: return out
        except Exception: pass
    raise RuntimeError("no answer")
K = "次の問題を解くのに必要な具体的な知識（因果関係）を1文で書いてください。問題が何について問うているかを取り違えないこと。1文だけを出力。\n\n"
for i in range(R):
    ka, kb = ask(K + F.fmt(a)).strip(), ask(K + F.fmt(b)).strip()
    v = ask("次の2つの知識は、実質的に同じ知識ですか（片方を理解すれば、もう片方も同じ理由で分かるか）。同じ分野というだけなら no。\n"
            f"知識1：{ka}\n知識2：{kb}\n最後の行に yes か no だけを書く。").strip().splitlines()[-1]
    print(f"[{i+1}] {a}: {ka}\n    {b}: {kb}\n    same? {v}")
