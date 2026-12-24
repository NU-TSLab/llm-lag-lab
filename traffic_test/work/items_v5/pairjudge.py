"""全ての組（30問どうし＋各問と Q31）を 1 組ずつ LLM に判定させる。正答は渡さない。
使い方: python3 pairjudge.py draft1 [対象のID,...]   出力: pairs_<draft>.json"""
import sys, json, random, re, importlib, pathlib, itertools, concurrent.futures as cf
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "app"))
import tt_models
name = sys.argv[1]; ITEMS = importlib.import_module(name).ITEMS
only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
TRAFFIC = json.load(open(pathlib.Path(__file__).resolve().parents[2] / "traffic.json"))
Q31 = next(q for q in TRAFFIC["questions"] if q["id"] == "Q31")["text"]
llm = tt_models.LLM("openai/gpt-oss-120b", 0.0, 3000)
def fmt(qid):
    if qid == "Q31": return f"[Q31]（記述問題）{Q31}"
    n = int(qid[1:]); it = ITEMS[n - 1]; o = it["options"][:]; random.Random(n).shuffle(o)
    return f"[{qid}] {it['text']}\n" + "\n".join(f"  {k}. {t}" for k, t in enumerate(o, 1))
ids = [f"C{n:02d}" for n in range(1, len(ITEMS) + 1)]
pairs = list(itertools.combinations(ids, 2)) + [(i, "Q31") for i in ids]
if only: pairs = [p for p in pairs if p[0] in only or p[1] in only]
RULE = ("あなたは試験問題の品質を確認する専門家です。交通信号の仕組みを問う2つの問題について、次の2点を0〜3で厳しく採点してください。\n"
 "same：2問が問う知識・因果関係の重なり。3=実質同じ知識を問う、2=片方を理解すればもう片方も同じ理由でほぼ解ける、1=同じ分野だが別の知識、0=関係なし。\n"
 "leak：一方の問題文・選択肢を読むと、もう一方の正答が分かってしまう度合い。3=ほぼ分かる、2=かなりの手がかりになる、1=わずかな手がかり、0=なし。\n"
 "JSONだけを出力: {\"same\":数字,\"leak\":数字,\"reason\":\"30字以内\"}\n\n")
def judge(p):
    for _ in range(3):
        try:
            out = llm.chat([{"role": "user", "content": RULE + fmt(p[0]) + "\n\n" + fmt(p[1])}]); break
        except RuntimeError as e:
            out = f"ERR {e}"
    if False: out = llm.chat([{"role": "user", "content": RULE + fmt(p[0]) + "\n\n" + fmt(p[1])}])
    m = re.search(r"\{.*\}", out, re.S)
    try: d = json.loads(m.group(0))
    except Exception: d = {"same": -1, "leak": -1, "reason": out[:60]}
    return {"pair": p, **d}
with cf.ThreadPoolExecutor(4) as ex:
    res = list(ex.map(judge, pairs))
out = pathlib.Path(f"pairs_{name}.json")
old = json.loads(out.read_text()) if out.exists() and only else []
keep = [r for r in old if tuple(r["pair"]) not in set(pairs)]
out.write_text(json.dumps(keep + res, ensure_ascii=False, indent=1))
flag = sorted([r for r in res if max(r["same"], r["leak"]) >= 2], key=lambda r: -max(r["same"], r["leak"]))
print(f"{len(res)} pairs judged, flagged (>=2): {len(flag)}, errors: {sum(r['same'] < 0 for r in res)}")
for r in flag: print(f"{r['pair'][0]}-{r['pair'][1]} same={r['same']} leak={r['leak']} {r['reason']}")
