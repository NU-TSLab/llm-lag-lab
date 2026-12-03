# ▶️ model_server_v13.py（2026-12-03）
# - model_server_v12 に 1 つだけ足した版：一度出てきた語・意味を尋ねている語を、文章難易度の計算からも除く（伏せる）。
#   詳しくは estimation_mask.py。応答の作り方・専門語彙・統合の基準は v12 と同じ。v12 は変更しない
# - start_v7.sh はまだ v12 を起動する（切り替えるかは未決定）。確認用に動かすなら Test_system で
#         EXP_MODEL_PORT=3102 ../rakuten-env/bin/python experiment_v7_20261202/2_model_server/model_server_v13.py
import os
import sys

HERE_V13 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE_V13)

import model_server_v12 as v12  # noqa: E402
import estimation_mask  # noqa: E402

v10, ms, v3 = v12.v10, v12.ms, v12.v3
V13_VERSION = "v13-2026-12-03a"


def estimate_comprehension(user_input: str) -> dict:
    hist, source = v10._request_seen_history()
    est = estimation_mask.estimate(user_input, hist, embedder=ms.embedder, data=v12.DATA)
    est["trace"]["specialized"]["context"]["history_source"] = source
    return est


v3._orig_estimate = estimate_comprehension
ms.ESTIMATION_METHOD = "main_level_2_data_v2_rule_mask"

_v12_server_info = ms.server_info


def server_info() -> dict:
    info = _v12_server_info()
    info["server"] = ("Test_system/experiment_v7_20261202/2_model_server/model_server_v13.py（model_server_v12 ＋ "
                      "一度出てきた語・意味を尋ねている語を文章難易度の計算からも伏せる）")
    info["v13"] = {"version": V13_VERSION, "mask": estimation_mask.MASK_VERSION, "placeholder": estimation_mask.PLACEHOLDER}
    info["estimation_method"] = ms.ESTIMATION_METHOD
    for f in ("model_server_v13.py", "estimation_mask.py"):
        info["source_hashes"][f] = ms._sha256(os.path.join(HERE_V13, f))
    return info


ms.server_info = server_info

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
