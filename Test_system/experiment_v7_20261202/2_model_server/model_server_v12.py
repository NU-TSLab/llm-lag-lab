# ▶️ model_server_v12.py
# - 理解度推定を「main_level_2 と同じ方式 ＋ 11/9 に作り直した辞書・例文 ＋ 基準の計算による統合」にした版（2026-12-02c）。v10・v11・既存ファイルは変更しない
#   1. 文章難易度：入力文に近い例文 5 件の難易度の平均（main_level_2 と同じ。近さは L2 距離）。例文は新しい 341 文（data/sentence_examples_v2.json）
#   2. 専門語彙難易度：GiNZA で取り出した語を辞書と照らす（main_level_2 と同じ手順）。辞書は新しい 4,035 語（difficulty_v2/new_technical_terms.json）
#   3. 統合：main_level_2 の分類プロンプトの基準（低 = 文章 ≤ 1.5 かつ 専門語彙 0〜1／高 = 文章 > 2.4 または 専門語彙 ≥ 2／それ以外 中）を計算で当てはめる
#      （LLM は呼ばない。同じ値なら必ず同じ結果）
#   一度出てきた専門語彙を除く決まりは v10・v11 と同じ。応答の作り方は v10 と同じ。詳しくは estimation_main_level_2.py
# - 起動：../start_v7.sh。モデルサーバーだけなら Test_system で
#         EXP_MODEL_PORT=3101 ../rakuten-env/bin/python experiment_v7_20261202/2_model_server/model_server_v12.py   （確認用は 3102）
#   初回だけ、例文の埋め込み（data/sentence_examples_v2_emb.npy）を作るので 2〜3 分余計にかかる
import os
import sys

HERE_V12 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE_V12)

import model_server_v10 as v10  # noqa: E402
import estimation_main_level_2 as ml2  # noqa: E402

ms, v3 = v10.ms, v10.v3
V12_VERSION = "v12-2026-12-02c"
DATA = ml2.DataV2(ms.embedder)


def estimate_comprehension(user_input: str) -> dict:
    hist, source = v10._request_seen_history()  # seen_history（chat1・chat2 を通した全発話）。なければ history
    est = ml2.estimate(user_input, hist, embedder=ms.embedder, db_url=ms.DIFFICULTY_DB_URL, data=DATA, integrate="rule")
    est["trace"]["specialized"]["context"]["history_source"] = source
    return est


v3._orig_estimate = estimate_comprehension
ms.ESTIMATION_METHOD = "main_level_2_data_v2_rule"  # 応答の記録（estimation_method）に残る名前

_v10_server_info = ms.server_info


def server_info() -> dict:
    info = _v10_server_info()
    info["server"] = ("Test_system/experiment_v7_20261202/2_model_server/model_server_v12.py（model_server_v10 ＋ "
                      "理解度推定を main_level_2 の方式に：近い例文の難易度 ＋ 辞書 ＋ 基準の計算。辞書・例文は 11/9 に作り直したもの）")
    info["v12"] = {"version": V12_VERSION, "estimation": ml2.ML2_VERSION, "sentence_metric": ml2.SENTENCE_METRIC,
                   "examples": len(DATA.examples), "terms": len(DATA.terms), "integrate": "rule"}
    info["estimation_method"] = ms.ESTIMATION_METHOD
    for f in ("model_server_v12.py", "estimation_main_level_2.py", "data/sentence_examples_v2.json"):
        info["source_hashes"][f] = ms._sha256(os.path.join(HERE_V12, f))
    info["source_hashes"]["difficulty_v2/new_technical_terms.json"] = ms._sha256(os.path.join(ml2.DICT_V2_DIR, "new_technical_terms.json"))
    return info


ms.server_info = server_info

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
