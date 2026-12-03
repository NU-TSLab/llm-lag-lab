# ▶️ model_server_v14.py（2026-12-03）
# - model_server_v12 の統合だけを替えた版：main_level_2 の分類プロンプトにある「6:4 の加重平均」で 低・中・高 を決める（estimation_weighted.py）
#   低の境は EXP_WEIGHTED_LOW_MAX（既定 1.0 = プロンプトの文言どおり）。応答の作り方・文章難易度・専門語彙難易度は v12 と同じ。v12・v13 は変更しない
#   （v13 の「語を文章難易度からも伏せる」は入れていない）
# - start_v7.sh はまだ v12 を起動する。確認用に動かすなら Test_system で
#         EXP_MODEL_PORT=3102 EXP_WEIGHTED_LOW_MAX=1.0 ../rakuten-env/bin/python experiment_v7_20261202/2_model_server/model_server_v14.py
import os
import sys

HERE_V14 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE_V14)

import model_server_v12 as v12  # noqa: E402
import estimation_weighted as ew  # noqa: E402

ms, ml2 = v12.ms, v12.ml2
V14_VERSION = "v14-2026-12-03a"
ml2.classify_rule = ew.classify_weighted  # v12 の estimate（integrate="rule"）がこれを呼ぶ
ms.ESTIMATION_METHOD = f"main_level_2_data_v2_weighted_{ew.LOW_MAX:g}"

_v12_server_info = ms.server_info


def server_info() -> dict:
    info = _v12_server_info()
    info["server"] = ("Test_system/experiment_v7_20261202/2_model_server/model_server_v14.py（model_server_v12 ＋ "
                      f"統合を 6:4 の加重平均に。低 ≤ {ew.LOW_MAX:g}・高 ≥ {ew.HIGH_MIN:g}）")
    info["v14"] = {"version": V14_VERSION, "weighted": ew.WEIGHTED_VERSION, "low_max": ew.LOW_MAX, "high_min": ew.HIGH_MIN}
    info["v12"]["integrate"] = "weighted"
    info["estimation_method"] = ms.ESTIMATION_METHOD
    for f in ("model_server_v14.py", "estimation_weighted.py"):
        info["source_hashes"][f] = ms._sha256(os.path.join(HERE_V14, f))
    return info


ms.server_info = server_info

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
