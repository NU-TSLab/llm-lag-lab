# 候補語を LLM（gpt-oss-120b・temperature 0）で判定する：語として成り立つか／初学者にとっての難しさ 0〜3
# 結果は out/term_ratings.jsonl に1行ずつ追記（途中から再開できる）
import sys, os, json, re
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main/Test_system")   # rag_eval.llm_call を読むだけ
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
import rag_eval
MODEL = json.load(open("/home/ts-lab/LLM/LLM_Main/Test_system/model_config.json"))["llm_model"]
PROMPT = """次の語は、工学系の研究論文（交通信号の制御、鉄道の信号・運行、脳活動の計測、ロボットや機械の安全など）から機械的に取り出した語の候補です。
それぞれについて、(1) 語として成り立つか、(2) その分野を学んだことのない大学生（初学者）にとっての難しさ、を判定してください。

(1) valid
- 1: 単語・専門用語・複合語として意味が通る
- 0: 語として成り立たない（文字の切れ端、PDF の文字化け、単語の途中で切れたもの、意味のない語の連結、人名・地名・所属名、図表番号など）

(2) level（valid=1 のときだけ。論文で使われている意味で判定する）
- 0: 一般語。日常生活や一般のニュースで普通に使い、初学者でも意味が分かる（例：研究、方法、渋滞、信号、データ、時間、結果）
- 1: やや専門的。一般にも使われるが、意味を正確に説明するには少し知識がいる（例：シミュレーション、アルゴリズム、最適化、パラメータ、探索）
- 2: 専門分野の基本用語。その分野の入門書や授業で最初に習うような語（例：遺伝的アルゴリズム、強化学習、標準偏差、突然変異（GA の操作として）、交叉）
- 3: その研究分野に特有の用語・略語。分野の外ではほとんど使われない（例：オフセット（信号制御の意味）、スプリット、現示、需要率、車群、DQN、滞留長）

語の一覧（番号: 語）
{items}

出力は JSON の配列だけにしてください。要素は {{"i": 番号, "valid": 0 または 1, "level": 0〜3 または null}} です。すべての番号について出力してください。"""

def rate(batch):
    items = "\n".join(f"{i}: {t}" for i, t in batch)
    for attempt in range(3):
        try:
            raw = rag_eval.llm_call(MODEL, PROMPT.format(items=items), max_tokens=3000) or ""
        except Exception:
            continue
        m = re.search(r"\[.*\]", raw, re.S)
        try:
            arr = json.loads(m.group(0)); got = {int(a["i"]): a for a in arr}
            if all(i in got for i, _ in batch):
                return [{"term": t, "valid": got[i].get("valid"), "level": got[i].get("level")} for i, t in batch]
        except Exception:
            pass
    return [{"term": t, "valid": None, "level": None, "error": "parse"} for i, t in batch]

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import common
# LLM に聞かない語：BCCWJ の段階1〜2の一般語（規則で 0）／論文に1回しか出ない2語以上の連結（複合語の切れ端が多い）
def _ask(r):
    if r["bccwj_band"] in (1, 2): return False
    return not (r["freq"] == 1 and len(list(common.TAGGER(r["term"]))) >= 2)   # 1回だけの2語以上の連結も聞かない（切れ端が多い）
cands = [r["term"] for r in json.load(open("out/candidates_raw.json", encoding="utf-8")) if _ask(r)]
out = "out/term_ratings.jsonl"
done = set()
if os.path.exists(out):
    done = {json.loads(l)["term"] for l in open(out, encoding="utf-8") if '"error"' not in l}
todo = [t for t in cands if t not in done]
B = 25
batches = [list(enumerate(todo[k:k + B])) for k in range(0, len(todo), B)]
print("未判定", len(todo), "件", len(batches), "回", flush=True)
with ThreadPoolExecutor(4) as pool, open(out, "a", encoding="utf-8") as f:
    for n, res in enumerate(pool.map(rate, batches), 1):
        for r in res: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        if n % 10 == 0: print(n, "/", len(batches), flush=True)
