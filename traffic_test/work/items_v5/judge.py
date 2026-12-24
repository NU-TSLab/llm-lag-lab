"""新しい問題の重複を LLM（gpt-oss-120b）で調べる。正答はプロンプトに含めない（選択肢は並べ替えて出す）。
使い方: python3 judge.py draft1 [回数]"""
import sys, json, random, re, importlib, pathlib, concurrent.futures as cf
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "app"))
import tt_models
mod = importlib.import_module(sys.argv[1]); ITEMS = mod.ITEMS
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
TRAFFIC = json.load(open(pathlib.Path(__file__).resolve().parents[2] / "traffic.json"))
Q31 = next(q for q in TRAFFIC["questions"] if q["id"] == "Q31")["text"]
llm = tt_models.LLM("openai/gpt-oss-120b", 0.3, 6000)

def shuffled(it, seed):
    o = it["options"][:]; random.Random(seed).shuffle(o); return o
lines = []
for n, it in enumerate(ITEMS, 1):
    opts = "\n".join(f"  {k}. {t}" for k, t in enumerate(shuffled(it, n), 1))
    lines.append(f"[C{n:02d}] {it['text']}\n{opts}")
lines.append(f"[Q31]（記述問題）{Q31}")
PROMPT = ("あなたは試験問題の品質を確認する専門家です。次は交通信号制御の『仕組み』を問う問題の一覧です。"
 "受験者はこの中から無作為に10問を解きます。\n"
 "次の2種類の問題の組を、漏れなくすべて挙げてください。\n"
 "(A) 重複：2問が実質的に同じ知識・同じ因果関係を問うていて、片方を理解すればもう片方も同じ理由で解けてしまう組。\n"
 "(B) 答えの漏れ：一方の問題文や選択肢を読むと、もう一方の正答がほぼ分かってしまう組。\n"
 "同じ分野（例：感応制御、系統制御）というだけでは重複にしないでください。問う知識が別なら挙げないこと。\n"
 "出力は JSON の配列だけ: [{\"pair\":[\"C01\",\"C02\"],\"kind\":\"A\"または\"B\",\"reason\":\"短い理由\",\"severity\":\"high\"または\"low\"}]。"
 "なければ [] を出力。\n\n" + "\n\n".join(lines))

def ask(_):
    out = llm.chat([{"role": "user", "content": PROMPT}])
    open(f"raw_{sys.argv[1]}_{_}.txt", "w").write(out)
    m = re.search(r"\[.*\]", out, re.S)
    return json.loads(m.group(0)) if m else []
with cf.ThreadPoolExecutor(runs) as ex:
    results = list(ex.map(ask, range(runs)))
agg = {}
for r in results:
    for f in r:
        key = tuple(sorted(f["pair"])) + (f.get("kind"),)
        agg.setdefault(key, []).append(f)
for key, fs in sorted(agg.items(), key=lambda kv: -len(kv[1])):
    print(f"{len(fs)}/{runs} {key[0]}-{key[1]} {key[2]} sev={[f.get('severity') for f in fs]} : {fs[0]['reason']}")

# 1問ずつ、何も見ずに解かせて正答キーと照合（正答は手元でだけ比べる）
def solve(n):
    it = ITEMS[n - 1]; opts = shuffled(it, n)
    q = it["text"] + "\n" + "\n".join(f"{k}. {t}" for k, t in enumerate(opts, 1)) + "\n番号だけを答えてください。"
    a = llm.chat([{"role": "user", "content": q}])
    m = re.search(r"[1-4]", a); pick = int(m.group(0)) if m else None
    return n, pick == opts.index(it["options"][0]) + 1, pick
with cf.ThreadPoolExecutor(8) as ex:
    sol = list(ex.map(solve, range(1, len(ITEMS) + 1)))
print("blind solve wrong:", [(f"C{n:02d}", p) for n, ok, p in sol if not ok] or "none")
