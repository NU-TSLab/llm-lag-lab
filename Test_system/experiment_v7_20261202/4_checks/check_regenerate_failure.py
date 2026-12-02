"""作り直し（_regenerate）で LLM サーバーがエラーを返しても、最初の回答が残ることの確認（2026-12-02 予備実験で見つかった不具合）
- 使い方（Test_system で）：../rakuten-env/bin/python experiment_v7_20261202/4_checks/check_regenerate_failure.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "2_model_server"), TS, os.path.dirname(TS)]
os.chdir(os.path.dirname(TS))
import model_server_v12  # noqa: E402,F401
import model_server as ms  # noqa: E402
import model_server_v10 as v10  # noqa: E402
import requests  # noqa: E402


def boom(*a, **k):
    raise requests.exceptions.HTTPError("500 Server Error: unexpected tokens remaining in message header")


v10._t10.info = {}
saved = v10._gen_call
v10._gen_call = boom  # 1 回目も送り直しも失敗する（予備実験と同じ）
try:
    out = v10._regenerate([{"role": "user", "content": "テスト"}], "（作り直し）")
finally:
    v10._gen_call = saved
assert out == "", out
assert v10._t10.info.get("regenerate_failed"), v10._t10.info
print("OK：作り直しが失敗しても例外にならず \"\"（最初の回答を残す）。記録：", v10._t10.info["regenerate_failed"][0][:80])
