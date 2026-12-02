# ▶️ export_prompt_texts.py（2026-12-02）：prompts_v7.py の指示文を、読みやすいテキストファイルに書き出す（prompt_texts/）
# - 実際に LLM に渡る文は prompts_v7.py が正本。指示文を直したら、これを実行し直してテキストをそろえる
# - 使い方（Test_system で）：../rakuten-env/bin/python experiment_v7_20261202/2_model_server/export_prompt_texts.py
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import prompts_v7 as p7  # noqa: E402

OUT = os.path.join(HERE, "prompt_texts")

FILES = [
    ("1_共通の指示（推定なし・推定あり）.txt",
     "LLM へのシステムへの指示。推定なしはこれだけ。推定ありは、これに 2〜4 のどれか（推定した理解度の段階）を足す",
     p7.COMMON_SYSTEM_V7),
    ("2_推定あり_低に足す指示.txt", "推定ありで、理解度を「低」と推定したときに 1 の後ろに足す", p7.LEVEL_ADD["低"].strip()),
    ("3_推定あり_中に足す指示.txt", "推定ありで、理解度を「中」と推定したときに 1 の後ろに足す", p7.LEVEL_ADD["中"].strip()),
    ("4_推定あり_高に足す指示.txt", "推定ありで、理解度を「高」と推定したときに 1 の後ろに足す", p7.LEVEL_ADD["高"].strip()),
    ("5_推定あり_質問の末尾の念押し.txt", "推定ありの「低」「中」で、ユーザーの質問のメッセージの末尾に足す（「高」と推定なしには足さない）",
     "【低】" + p7.LOW_REMINDER_V7.strip() + "\n\n【中】" + p7.MID_REMINDER_V7.strip()),
    ("6_作り直しのときに足す指示（両条件）.txt",
     "model_server_v10.py が、答えに問題があったときだけ質問の末尾に足して 1 回作り直す（両条件で同じ）",
     "【範囲外の一文で答えたが、関係する資料が見つかっていたとき】" + p7.OUT_OF_SCOPE_RECHECK_V7
     + "\n\n【「書かれていません」と断ったが、関係する資料が見つかっていたとき】" + p7.REFUSAL_NUDGE_V7
     + "\n\n【資料にない数値が答えに入っていたとき（{numbers} にはその数値が入る）】" + p7.NUMBER_NUDGE_V7),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, note, body in FILES:
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            f.write(f"# {note}\n# 版：{p7.V7_PROMPT_VERSION}（正本は prompts_v7.py。このファイルは export_prompt_texts.py で書き出したもの）\n\n{body.strip()}\n")
    print(f"✅ {OUT} に {len(FILES)} ファイル（{p7.V7_PROMPT_VERSION}）")


if __name__ == "__main__":
    main()
