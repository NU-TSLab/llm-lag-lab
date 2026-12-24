"""LLM に何も見せずに 1 問ずつ解かせ、手元の正答と比べる（正答は LLM に渡さない）。使い方: python3 solve.py patch2 [回数]"""
import sys, re, random, importlib, pathlib, concurrent.futures as cf
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "app"))
import tt_models
ITEMS = importlib.import_module(sys.argv[1]).ITEMS; R = int(sys.argv[2]) if len(sys.argv) > 2 else 3
llm = tt_models.LLM("openai/gpt-oss-120b", 0.7, 4000)
def solve(job):
    n, r = job; it = ITEMS[n - 1]; o = it["options"][:]; random.Random(n * 100 + r).shuffle(o)
    q = it["text"] + "\n" + "\n".join(f"{k}. {t}" for k, t in enumerate(o, 1)) + "\n番号だけを答えてください。"
    for _ in range(4):
        try:
            m = re.search(r"[1-4]", llm.chat([{"role": "user", "content": q}])); break
        except RuntimeError: m = None
    return n, (m and int(m.group(0)) == o.index(it["options"][0]) + 1)
with cf.ThreadPoolExecutor(3) as ex:
    res = list(ex.map(solve, [(n, r) for n in range(1, 31) for r in range(R)]))
from collections import defaultdict
ok = defaultdict(int)
for n, good in res: ok[n] += bool(good)
print("all correct:", sum(v == R for v in ok.values()), "/ 30")
print("missed:", {f"C{n:02d}": f"{ok[n]}/{R}" for n in range(1, 31) if ok[n] < R} or "none")
