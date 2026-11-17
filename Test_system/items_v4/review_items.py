#!/usr/bin/env python3
# ▶️ items_v4/review_items.py（2026-11-17）：テスト問題 traffic-v4 の添削（自動の確認）
# 1. 体裁：段階ごとの語のきまり（低 = 専門語なし、中 = 専門語に（ ）の説明、高 = 専門語あり）と、
#    実験と同じ理解度推定（モデルサーバーの /estimate、LLM は使わない）で問題文＋選択肢の段階を見る
# 2. 正答が一つに決まるか：LLM が根拠の論文を読み、正答を知らずに解く（key と一致するか）
# 3. 常識だけで解けないか：LLM が論文を読まずに「交通の専門知識のない人の常識」だけで解く（参考値）
# 4. 批評：LLM が正答と根拠を見て、事実の誤り・あいまいさ・別解・手がかり（長さなど）・体裁の違反を指摘する
# - LLM は共有サーバー（.env の LOCAL_LLM_*）。1 問 3 回、順番に呼ぶ。結果は review/<版>.json と .md
#   使い方: ../../rakuten-env/bin/python review_items.py [問題id ...]（省略で全問）
import json, os, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from dotenv import dotenv_values  # noqa: E402
from openai import OpenAI  # noqa: E402
from items_src import ITEMS, VERSION  # noqa: E402

ENV = dotenv_values(os.path.join(ROOT, ".env"))
client = OpenAI(base_url=ENV["LOCAL_LLM_BASE_URL"], api_key=ENV.get("LOCAL_LLM_API_KEY") or "x", timeout=300)
MODEL = ENV.get("LOCAL_LLM_MODEL") or "openai/gpt-oss-120b"
PAPERS = os.path.join(ROOT, "20261021", "論文", "交通")
ESTIMATE_URL = os.getenv("ESTIMATE_URL", "http://127.0.0.1:3101/estimate")

# 低では使わない語（研究の専門語・カタカナ語）
JARGON = ["オフセット", "スプリット", "サイクル", "GA", "遺伝", "アルゴリズム", "ATT", "旅行時間", "DQN", "強化学習",
          "深層", "シミュレ", "初期個体", "個体", "世代", "需要率", "現示", "パターン", "探索", "最適", "系統制御",
          "車群", "リンク長", "標準路長", "突然変異", "交叉", "収束", "分散", "標準偏差", "RMSE", "CNN", "LSTM",
          "過飽和", "報酬", "エージェント", "パラメータ", "フィットネス", "One-hot", "滞留"]
# 中で（ ）の説明が要る語（初出の直後に（ か ：がある）
NEEDS_GLOSS = ["オフセット", "スプリット", "遺伝的アルゴリズム", "GA", "平均旅行時間", "深層学習", "突然変異", "標準路長",
               "サイクル", "DQN", "ATT", "可変分解能", "適応型GA"]
LEVEL_DEF = ("低 = 研究の専門語を一切使わない日常の言葉（オフセット・スプリット・GA・ATT・DQN・シミュレーション・世代・最適 などを使わない）。"
             "中 = 研究の専門語は使ってよいが、初めて出るところで（ ）に易しい説明を付ける。"
             "高 = 研究の専門語を説明なしで使い、数値・式・手法の細部まで問う。")


def paper_text(pid: str) -> str:
    import fitz
    d = fitz.open(os.path.join(PAPERS, pid + ".pdf"))
    return re.sub(r"\s+", " ", "".join(p.get_text() for p in d))


def item_text(it: dict) -> str:
    return it["question"] + "\n" + "\n".join(f"{i}. {o}" for i, o in enumerate(it["options"]))


def style_check(it: dict) -> dict:
    txt = it["question"] + " " + " ".join(it["options"])
    out = {}
    if it["difficulty"] == "低":
        out["jargon"] = [w for w in JARGON if w in txt]
    if it["difficulty"] == "中":
        missing = []
        for w in NEEDS_GLOSS:
            k = txt.find(w)
            if k >= 0:
                tail = txt[k + len(w):k + len(w) + 3]
                if not re.match(r"^[^。、]{0,2}[（(：]", tail) and "（" + w not in txt:
                    missing.append(w)
        out["gloss_missing"] = missing
    lens = [len(o) for o in it["options"]]
    longest = max(range(4), key=lambda i: lens[i])
    out["option_lengths"] = lens
    out["correct_is_uniquely_longest"] = (longest in it["correct"] and len(it["correct"]) == 1
                                          and sorted(lens)[-1] - sorted(lens)[-2] >= 10)
    return out


def estimate(text: str) -> dict:
    req = urllib.request.Request(ESTIMATE_URL, data=json.dumps({"text": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        e = json.loads(r.read())
    return {"comprehension": e["comprehension"], "sentence": e["sentence_score"], "vocab": e["vocab_score"],
            "terms": e.get("specialized_terms")}


def llm(system: str, user: str, max_tokens=1500) -> str:
    for k in range(3):
        try:
            r = client.chat.completions.create(model=MODEL, temperature=0, max_tokens=max_tokens,
                                               reasoning_effort="low",
                                               messages=[{"role": "system", "content": system},
                                                         {"role": "user", "content": user}])
            return (r.choices[0].message.content or "").strip()
        except Exception as e:  # noqa: BLE001
            if k == 2:
                return f"ERROR {type(e).__name__}: {e}"
            time.sleep(5)


def parse_json(s: str) -> dict:
    m = re.search(r"\{.*\}", s, re.S)
    try:
        return json.loads(m.group(0)) if m else {"raw": s}
    except Exception:
        return {"raw": s}


def answer_with_paper(it, papers) -> dict:
    sys_ = "あなたは論文の内容についての多肢選択問題を解く人です。与えられた論文だけを根拠に答えてください。"
    user = ("［論文］\n" + papers + "\n\n［問題］（あてはまる選択肢をすべて選ぶ。1つ以上）\n" + item_text(it) +
            '\n\nJSON だけで答えてください：{"selected":[番号...],"reason":"根拠を短く"}')
    return parse_json(llm(sys_, user, 1200))


def answer_commonsense(it) -> dict:
    sys_ = ("あなたは交通工学・信号制御・AI・最適化の知識がまったくない一般の大人です。研究の内容は何も知りません。"
            "専門知識は使わず、日常の常識と文の読み取りだけで答えてください。分からなければ常識的にもっともらしいものを選んでください。")
    user = ("［問題］（あてはまる選択肢をすべて選ぶ。1つ以上）\n" + item_text(it) +
            '\n\nJSON だけで答えてください：{"selected":[番号...],"confidence":"high|mid|low","reason":"短く"}')
    return parse_json(llm(sys_, user, 800))


def critique(it, papers) -> dict:
    sys_ = ("あなたは理解度テストの問題を添削する専門家です。論文に照らして厳しく確認し、JSON だけで答えてください。")
    user = (f"［論文］\n{papers}\n\n［問題の段階のきまり］{LEVEL_DEF}\n\n"
            f"［問題］段階：{it['difficulty']}　区分：{it['category']}\n{item_text(it)}\n"
            f"［正答］{it['correct']}\n［作成者の根拠］{it['explanation']}\n\n"
            "次を確認してください。\n"
            "1 正答が論文の記述と合っているか（事実の誤り）\n"
            "2 誤答の選択肢に、論文から見て正しい（または正しいと言える）ものがないか（別解）\n"
            "3 問題文・選択肢があいまいで、解釈によって答えが変わらないか\n"
            "4 段階のきまりを守っているか（低で専門語を使っていないか、中で説明が付いているか、高が十分に専門的か）\n"
            "5 論文を読まなくても常識や文の形（長さ・言い回し・極端な表現）だけで正答が分かってしまわないか\n"
            "6 区分（背景・目的／方法／結果／考察）に合った内容か\n"
            '{"fact_ok":true/false,"alt_correct":[番号],"ambiguous":true/false,"style_ok":true/false,'
            '"guessable":true/false,"category_ok":true/false,"severity":"none|minor|major",'
            '"issues":["指摘を短く"],"suggestion":"直し方を短く"}')
    return parse_json(llm(sys_, user, 1500))


def main():
    ids = set(sys.argv[1:])
    targets = [it for it in ITEMS if not ids or it["id"] in ids]
    cache = {}
    results = []
    for it in targets:
        t0 = time.time()
        srcs = it["sources"][:3]
        for s in srcs:
            cache.setdefault(s, paper_text(s))
        papers = "\n\n".join(f"【{s}】{cache[s]}" for s in srcs)
        r = {"id": it["id"], "difficulty": it["difficulty"], "category": it["category"], "correct": it["correct"],
             "style": style_check(it)}
        try:
            r["estimate_question"] = estimate(it["question"])
            r["estimate_options"] = [estimate(o) for o in it["options"]]
        except Exception as e:  # noqa: BLE001
            r["estimate_error"] = str(e)
        r["with_paper"] = answer_with_paper(it, papers)
        r["commonsense"] = answer_commonsense(it)
        r["critique"] = critique(it, papers)
        r["sec"] = round(time.time() - t0, 1)
        results.append(r)
        print(it["id"], r["sec"], "s", flush=True)
    os.makedirs(os.path.join(HERE, "review"), exist_ok=True)
    tag = VERSION + ("" if not ids else "_" + "_".join(sorted(ids))[:60])
    with open(os.path.join(HERE, "review", f"{tag}.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("saved", tag)


if __name__ == "__main__":
    main()
