# ▶️ model_server_v15.py（2026-12-03）
# - ③ と ④ を組み合わせた版：model_server_v13（④ 一度出てきた語・意味を尋ねている語を文章難易度からも伏せる）に、
#   v14 の統合（③ 6:4 の加重平均。estimation_weighted.py）を入れる。v12〜v14 は変更しない
#   - EXP_WEIGHTED_MODE：weighted（③ 加重平均だけ。既定）／mixed（「高」は今の基準、「低」は加重平均）
#   - EXP_WEIGHTED_LOW_MAX：低の境（既定 1.0）
# - start_v7.sh はまだ v12 を起動する。確認用に動かすなら Test_system で
#         EXP_MODEL_PORT=3102 EXP_WEIGHTED_MODE=mixed EXP_WEIGHTED_LOW_MAX=1.0 ../rakuten-env/bin/python experiment_v7_20261202/2_model_server/model_server_v15.py
import os
import sys

HERE_V15 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE_V15)

import model_server_v13 as v13  # noqa: E402
import estimation_weighted as ew  # noqa: E402

ms, ml2 = v13.ms, v13.v12.ml2
V15_VERSION = "v15-2026-12-03a"
ml2.classify_rule = ew.classify_weighted  # v12 の estimate と、estimation_mask（伏せた後の分類）の両方がこれを呼ぶ
ms.ESTIMATION_METHOD = f"main_level_2_data_v2_mask_{ew.MODE}_{ew.LOW_MAX:g}"

_v13_server_info = ms.server_info


def server_info() -> dict:
    info = _v13_server_info()
    info["server"] = ("Test_system/experiment_v7_20261202/2_model_server/model_server_v15.py（model_server_v13 ＋ "
                      f"統合を {ew.MODE}（低の境 {ew.LOW_MAX:g}）に）")
    info["v15"] = {"version": V15_VERSION, "weighted": ew.WEIGHTED_VERSION, "mode": ew.MODE, "low_max": ew.LOW_MAX}
    info["estimation_method"] = ms.ESTIMATION_METHOD
    for f in ("model_server_v15.py", "estimation_weighted.py"):
        info["source_hashes"][f] = ms._sha256(os.path.join(HERE_V15, f))
    return info


ms.server_info = server_info

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
