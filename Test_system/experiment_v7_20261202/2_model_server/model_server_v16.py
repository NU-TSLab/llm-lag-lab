# ▶️ model_server_v16.py（2026-12-03）
# - model_server_v15（③ 統合 ＋ ④ 伏せる）に、補正 a（意味を尋ねている語を文のどこからでも拾う。estimation_asked.py）を足した版。
#   v12〜v15 は変更しない
#   - 統合は v15 と同じく EXP_WEIGHTED_MODE（weighted／mixed）・EXP_WEIGHTED_LOW_MAX（低の境）で決める
# - start_v7.sh はまだ v12 を起動する。確認用に動かすなら Test_system で
#         EXP_MODEL_PORT=3102 EXP_WEIGHTED_MODE=mixed EXP_WEIGHTED_LOW_MAX=1.0 ../rakuten-env/bin/python experiment_v7_20261202/2_model_server/model_server_v16.py
import os
import sys

HERE_V16 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE_V16)

import model_server_v15 as v15  # noqa: E402
import estimation_asked as ea  # noqa: E402

v13 = v15.v13
v12, v10, ms, v3 = v13.v12, v13.v10, v13.ms, v13.v3
ew = v15.ew
V16_VERSION = "v16-2026-12-03a"
ea.install()


def estimate_comprehension(user_input: str) -> dict:
    hist, source = v10._request_seen_history()
    est = ea.estimate(user_input, hist, embedder=ms.embedder, data=v12.DATA)
    est["trace"]["specialized"]["context"]["history_source"] = source
    return est


v3._orig_estimate = estimate_comprehension
ms.ESTIMATION_METHOD = f"main_level_2_data_v2_mask_asked_{ew.MODE}_{ew.LOW_MAX:g}"
_v15_server_info = ms.server_info


def server_info() -> dict:
    info = _v15_server_info()
    info["server"] = ("Test_system/experiment_v7_20261202/2_model_server/model_server_v16.py（model_server_v15 ＋ "
                      "意味を尋ねている語を文のどこからでも拾う）")
    info["v16"] = {"version": V16_VERSION, "asked": ea.ASKED_VERSION}
    info["estimation_method"] = ms.ESTIMATION_METHOD
    for f in ("model_server_v16.py", "estimation_asked.py"):
        info["source_hashes"][f] = ms._sha256(os.path.join(HERE_V16, f))
    return info


ms.server_info = server_info

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
