# 意図ごとに 初級・中級・上級 の質問文の候補を LLM に書かせる（候補。採用は jReadability で決める）
import sys, os, json, re
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main/Test_system")
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
import rag_eval, intents
MODEL = json.load(open("/home/ts-lab/LLM/LLM_Main/Test_system/model_config.json"))["llm_model"]
PROMPT = """交通信号の制御などの研究論文について答える対話システムに、ユーザが入力する質問文を作ってください。
質問の意図：「{intent}」

次の3種類の書き方で、それぞれ {n} 文ずつ、言い回しや語を変えて作ってください。
- easy：初めてこの分野に触れる人の書き方。短く、話し言葉で、漢字の熟語（漢語）をなるべく使わない。カタカナ語や「？」は使ってよい。1文。
- mid：ふつうの丁寧な質問。漢語をいくつか含む。1〜2文。
- hard：専門的な知識のある人の書き方。書き言葉で、漢語の熟語や専門用語を多く使い、長めの1〜2文。

ルール：
- 実際にユーザが入力欄に打ち込むような自然な文にする（説明文や前置きは付けない）。
- 同じ種類の中で、ほとんど同じ文を繰り返さない。
出力は JSON だけ：{{"easy": [...], "mid": [...], "hard": [...]}}"""
def gen(item):
    key, intent, n = item
    for _ in range(3):
        try:
            raw = rag_eval.llm_call(MODEL, PROMPT.format(intent=intent, n=n), max_tokens=3000) or ""
            j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            return {"intent": key, "intent_text": intent, **{k: j.get(k, []) for k in ("easy", "mid", "hard")}}
        except Exception:
            continue
    return {"intent": key, "intent_text": intent, "error": True}
if __name__ == "__main__":
    which, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    items = [(k, t, n) for k, t in getattr(intents, which)]
    with ThreadPoolExecutor(3) as pool:
        res = list(pool.map(gen, items))
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(which, len(res), "意図", "失敗", sum(1 for r in res if r.get("error")))
