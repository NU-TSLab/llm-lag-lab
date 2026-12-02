# ▶️ model_server_v11.py
# - model_server_v10.py の理解度推定を、main_level_2.py と同じ方式に替えた版（2026-12-02）。v10・既存ファイルは変更しない
#   推定：文章難易度（近い例文 5 件の難易度の平均）＋ 専門語彙難易度（technical_terms）→ main_level_2 の分類プロンプトで LLM が 低/中/高
#   一度出てきた専門語彙を除く決まりは v10 と同じ（estimation_main_level_2.apply_seen。アプリが送る seen_history を使う）
#   詳しくは estimation_main_level_2.py
# - 応答の作り方（作り話の防止・数値の確かめ・参考文献の除外・指示文 prompts_v7）は v10 と同じ。推定は両条件で行う（なし条件は記録だけ）
# - LLM の呼び出しが 1 回増える（分類。約 2〜3 秒）。両条件で同じ
# - 起動：../start_v7.sh。モデルサーバーだけなら Test_system で
#         EXP_MODEL_PORT=3101 ../rakuten-env/bin/python experiment_v7_20261202/2_model_server/model_server_v11.py   （確認用は 3102）
#   近い例文の選び方は EXP_SENTENCE_METRIC=l2（既定。main_level_2 と同じ L2 距離）／cosine（コサイン類似度）
import os
import sys

HERE_V11 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE_V11)

import model_server_v10 as v10  # noqa: E402  （v8・v10 までの差し替えを読み込む）
import estimation_main_level_2 as ml2  # noqa: E402
from gpt_state_generator_oss import GPTStateLLM  # noqa: E402

ms, v3 = v10.ms, v10.v3
V11_VERSION = "v11-2026-12-02a"
# main_level_2.py と同じ：GPTStateLLM(model_name="openai/gpt-oss-120b", max_tokens=256)
# （ms.llm は model_server_v7 で「呼ばない」ものに替えてあるので、分類には別に作る）
classifier_llm = GPTStateLLM(model_name=ms.LLM_MODEL, max_tokens=256)


def estimate_comprehension(user_input: str) -> dict:
    hist, source = v10._request_seen_history()  # seen_history（chat1・chat2 を通した全発話）。なければ history
    est = ml2.estimate(user_input, hist, embedder=ms.embedder, db_url=ms.DIFFICULTY_DB_URL, llm=classifier_llm,
                       prompt_fn=ms.difficulty_prompt)
    est["trace"]["specialized"]["context"]["history_source"] = source
    return est


v3._orig_estimate = estimate_comprehension  # v3 の estimate_comprehension（確認用の理解度の固定）がこれを呼ぶ
ms.ESTIMATION_METHOD = "main_level_2"       # 応答の記録（estimation_method）に残る名前

_v10_server_info = ms.server_info


def server_info() -> dict:
    info = _v10_server_info()
    info["server"] = ("Test_system/experiment_v7_20261202/2_model_server/model_server_v11.py（model_server_v10 ＋ "
                      "理解度推定を main_level_2 の方式に戻す：近い例文の難易度 ＋ technical_terms ＋ LLM の分類）")
    info["v11"] = {"version": V11_VERSION, "estimation": ml2.ML2_VERSION, "sentence_metric": ml2.SENTENCE_METRIC,
                   "classifier": {"model": classifier_llm.model_name, "max_tokens": classifier_llm.max_tokens}}
    info["estimation_method"] = "main_level_2"
    for f in ("model_server_v11.py", "estimation_main_level_2.py"):
        info["source_hashes"][f] = ms._sha256(os.path.join(HERE_V11, f))
    return info


ms.server_info = server_info

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
