# ▶️ server_v6_test.py
# - 本番と同じ model_server_v8 を読み込み、応答のプロンプトだけを prompts_v6_test.py（07_プロンプト修正案.md の修正後）に差し替えて、
#   テスト用のポートで起動する（2026-12-01）。既存のファイルは変更しない（読み込んだあと、メモリ上で差し替えるだけ）
# - 差し替えるもの：共通の指示、推定ありの「低」「中」「高」の追加、「低」「中」の念押し、断ったときの作り直しの念押し
# - 止めるもの：「低」の書き直し（修正案で削除）
# - 変えないもの：検索、推定、会話の要約・質問の言い換え、作り直しの判定、後処理、生成の設定
# - 起動：Test_system で  EXP_MODEL_PORT=3102 ../rakuten-env/bin/python prompt_v6_test_20261201/server_v6_test.py
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
sys.path.insert(0, TS)
sys.path.insert(0, HERE)
assert os.getenv("EXP_MODEL_PORT") not in (None, "3101"), "本番のポート 3101 では起動しない"

import model_server_v8 as v8  # noqa: E402  （本番と同じ差し替えの連鎖を読み込む）
import model_server_v3 as v3  # noqa: E402
import prompts, prompts_low0, prompts_v3, prompts_v5  # noqa: E402
import prompts_v6_test as p6  # noqa: E402

ms = v8.ms
prompts.COMMON_SYSTEMS[ms.PROMPT_KEY] = p6.COMMON_SYSTEM_V6
prompts_v3.system_prompt = p6.system_prompt          # 推定なし・推定あり（低・中・高）のシステムへの指示
prompts_low0.LOW_REMINDER = p6.LOW_REMINDER_V6
prompts_v3.MID_REMINDER = p6.MID_REMINDER_V6
prompts_v5.REFUSAL_NUDGE = p6.REFUSAL_NUDGE_V6
v3.low_problems = lambda text: ([], {"rewrite": "disabled_v6test"})   # 「低」の書き直しを止める
_pv = prompts.prompt_version
prompts.prompt_version = lambda version="v1": f"{_pv(version)}+{p6.V6_TEST_VERSION}"

# 差し替えが効いているかを、実際の組み立て関数で確かめて記録する
chunks = [("（資料の本文の例）", "例の論文")]
check = {}
for cond, lv in (("without", "低"), ("with", "低"), ("with", "中"), ("with", "高")):
    msgs = prompts.build_messages(cond, "テストの質問", chunks, None, [], lv, None, ms.PROMPT_KEY)
    sysmsg, last = msgs[0]["content"], msgs[-1]["content"]
    check[f"{cond}_{lv}"] = {"has_scope": "［答えられる範囲］" in sysmsg, "old_rule_gone": "断らずに答えてください" not in sysmsg,
                             "has_length_rule": ("3〜5文" in sysmsg) or ("40字" in sysmsg) or ("50字" in sysmsg),
                             "level_block": "［ユーザーに合わせた説明の難しさ］" in sysmsg, "reminder": last.split("［質問］")[-1][-60:]}
    with open(os.path.join(HERE, f"effective_prompt_{cond}_{lv}.txt"), "w", encoding="utf-8") as f:
        f.write(sysmsg + "\n\n===== 最後のメッセージ =====\n" + last)
assert all(v["has_scope"] and v["old_rule_gone"] and not v["has_length_rule"] for v in check.values()), check
assert not check["without_低"]["level_block"] and all(check[k]["level_block"] for k in ("with_低", "with_中", "with_高"))
with open(os.path.join(HERE, "effective_prompt_check.json"), "w", encoding="utf-8") as f:
    json.dump({"version": prompts.prompt_version(ms.PROMPT_KEY), "check": check}, f, ensure_ascii=False, indent=1)

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.environ["EXP_MODEL_PORT"]), threaded=True)
