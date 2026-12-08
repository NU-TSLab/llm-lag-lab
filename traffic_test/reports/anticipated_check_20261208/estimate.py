# estimate.py
# anticipated_questions_traffic.json の 102 文を、実験サイトと同じ理解度推定（tt_estimation）と質問の受付判定（tt_chat_guard）に通す。
#   - 各文を「その問題で最初にした質問」として推定する（前の質問・応答なし。問題文に出てきた語は除く＝今のサイト 08c と同じ）
#   - 比べるため、問題文の語を除かない推定（08b まで）も出す
import sys

sys.dont_write_bytecode = True
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
TT = HERE.parents[1]
sys.path.insert(0, str(TT / "app"))
import tt_chat_guard  # noqa: E402
import tt_estimation  # noqa: E402
import tt_models  # noqa: E402
import server  # noqa: E402  （問題文の組み立てだけ使う。サーバーは起動しない）

items = json.load(open(TT / "anticipated_questions_traffic.json", encoding="utf-8"))
qs = {q["id"]: q for q in json.load(open(TT / "traffic.json", encoding="utf-8"))["questions"]}
emb = tt_models.PlamoEmbedder()
est = tt_estimation.Estimator(emb)
out = []
for x in items:
    q = qs.get(x["question"])
    vec = emb.encode(x["utterance"])
    seen = [server.question_text_for_estimation(q)] if q else []
    e = est.estimate(x["utterance"], vec, [], [], seen)
    e0 = est.estimate(x["utterance"], vec, [], [], [])
    guard = tt_chat_guard.rejection_reason(x["utterance"], q) if q else None
    out.append({**x, "level": e["level"], "sentence": e["sentence"]["score"], "vocab": e["vocab"]["score"],
                "weighted": e["weighted"], "terms": [{k: t.get(k) for k in ("term", "value", "result", "excluded")} for t in e["vocab"]["terms"]],
                "level_without_question_terms": e0["level"], "guard": guard})
    print(x["id"], e["level"], e0["level"], guard or "", flush=True)
json.dump(out, open(HERE / "estimates.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
