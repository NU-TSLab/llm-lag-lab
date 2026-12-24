import json, random, pathlib
ITEMS = []
TRAFFIC = json.load(open(pathlib.Path(__file__).resolve().parents[2] / "traffic.json"))
Q31 = next(q for q in TRAFFIC["questions"] if q["id"] == "Q31")["text"]
def fmt(qid):
    if qid == "Q31": return f"[Q31]（記述問題）{Q31}"
    n = int(qid[1:]); it = ITEMS[n - 1]; o = it["options"][:]; random.Random(n).shuffle(o)
    return f"[{qid}] {it['text']}\n" + "\n".join(f"  {k}. {t}" for k, t in enumerate(o, 1))
