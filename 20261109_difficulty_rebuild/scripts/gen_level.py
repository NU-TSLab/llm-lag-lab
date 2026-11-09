# 足りない段階だけを、段階ごとの書き方の指示つきで追加で書かせる（採用は select_sentences.py が jReadability で決める）
import sys, os, json, re, collections as C
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main/Test_system")
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
import rag_eval, intents, jread
MODEL = json.load(open("/home/ts-lab/LLM/LLM_Main/Test_system/model_config.json"))["llm_model"]
HINT = {
 1: "とても短い（5〜10語ほど）、やさしい話し言葉の質問。漢字の熟語（漢語）はできるだけ使わず、カタカナ語や「です・ます」を使い、文末は「？」にする。例：「オフセットってなんですか？」「AIってどうやって決めてるんですか？」",
 2: "ふつうの丁寧な質問を1文で（10〜20語ほど）。漢語を2〜3個まで含め、長くしすぎない。例：「信号の時間はどのように決められているのですか？」",
 3: "専門的な書き言葉で、漢語の熟語や専門用語を多く使った長めの質問（20語以上）。例：「交通流の時間変動に対応した最適オフセットの探索手法について説明してください。」",
}
PROMPT = """交通信号の制御などの研究論文について答える対話システムに、ユーザが入力する質問文を作ってください。
質問の意図：「{intent}」
書き方：{hint}
言い回しや語を変えて {n} 文作ってください。実際にユーザが入力欄に打ち込むような自然な文にしてください。
出力は JSON の文字列の配列だけ：["...", "..."]"""
def gen(item):
    key, intent, lv, n = item
    for _ in range(3):
        try:
            raw = rag_eval.llm_call(MODEL, PROMPT.format(intent=intent, hint=HINT[lv], n=n), max_tokens=2000) or ""
            return key, intent, lv, json.loads(re.search(r"\[.*\]", raw, re.S).group(0))
        except Exception:
            continue
    return key, intent, lv, []
if __name__ == "__main__":
    src, out, which, K, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    cands = json.load(open(src, encoding="utf-8"))
    have = C.Counter()
    for c in cands:
        for key in ("easy", "mid", "hard"):
            for t in c.get(key, []):
                x = jread.score(t)
                if jread.margin(x) >= 0.2: have[(c["intent"], jread.level(x))] += 1
    items = [(k, t, lv, n) for k, t in getattr(intents, which) for lv in (1, 2, 3) if have[(k, lv)] < K]
    print("追加で書かせる（意図×段階）", len(items), flush=True)
    with ThreadPoolExecutor(3) as pool:
        res = list(pool.map(gen, items))
    name = {1: "easy", 2: "mid", 3: "hard"}
    by = {c["intent"]: c for c in cands if not c.get("error")}
    for key, intent, lv, arr in res:
        c = by.setdefault(key, {"intent": key, "intent_text": intent, "easy": [], "mid": [], "hard": []})
        c[name[lv]] = c.get(name[lv], []) + [a for a in arr if isinstance(a, str)]
    json.dump(list(by.values()), open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
