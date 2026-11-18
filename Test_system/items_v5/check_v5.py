#!/usr/bin/env python3
# ▶️ items_v5/check_v5.py（2026-11-18）：v5 のテスト問題の自動確認（items_v4/review_items.py の LLM 接続と論文の読み込みを使う。既存ファイルは変更しない）
# 1. 論文だけを根拠に解く → 正答と一致するか（正答が 1 つに決まるか）
# 2. 論文を読まずに、交通・AI の知識のない人の常識だけで解く → 当たるか（当たる問題は、対話の効果を測れない）
# 3. 批評：事実の誤り・別解・あいまいさ・専門語の有無・手がかり（長さ・言い回し）
#   使い方: PYTHONDONTWRITEBYTECODE=1 ../../rakuten-env/bin/python check_v5.py 出力.json
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "items_v4"))
import review_items as rv  # noqa: E402

TESTS = json.load(open(os.path.join(HERE, "test_items_v5.json")))["tests"]
TASKS = json.load(open(os.path.join(HERE, "tasks_v5.json")))


def text(it):
    return it["question"] + "\n" + "\n".join(f"{i}. {o}" for i, o in enumerate(it["options"]))


def with_paper(it, paper):
    return rv.parse_json(rv.llm("あなたは論文の内容についての4択問題を解く人です。与えられた論文だけを根拠に答えてください。",
                                f"［論文］\n{paper}\n\n［問題］（正しいものを1つ選ぶ）\n{text(it)}\n\n"
                                'JSON だけで答えてください：{"selected":番号,"reason":"根拠を短く"}', 1200))


def commonsense(it):
    return rv.parse_json(rv.llm("あなたは交通工学・信号制御・AI・最適化の知識がまったくない一般の大人です。研究の内容は何も知りません。"
                                "専門知識は使わず、日常の常識と文の読み取りだけで答えてください。分からなければ、もっともらしいものを選んでください。",
                                f"［問題］（正しいものを1つ選ぶ）\n{text(it)}\n\n"
                                'JSON だけで答えてください：{"selected":番号,"confidence":"high|mid|low","reason":"短く"}', 800))


def critique(it, paper):
    return rv.parse_json(rv.llm(
        "あなたは理解度テストの問題を添削する専門家です。論文に照らして厳しく確認し、JSON だけで答えてください。",
        f"［論文］\n{paper}\n\n［問題］段階：{it['difficulty']}　区分：{it['category']}\n{text(it)}\n"
        f"［正答］{it['correct'][0]}\n［作成者の根拠］{it['evidence']}\n\n"
        "きまり：問題文・選択肢は専門用語を使わない日常の言葉で書く。細かい数値は問わない。正解は1つ。\n"
        "次を確認してください。1 正答が論文と合っているか 2 誤答の中に論文から見て正しいと言えるものがないか（別解）"
        " 3 あいまいで解釈により答えが変わらないか 4 専門用語を使っていないか"
        " 5 論文を読まなくても常識や文の形（長さ・言い回し・極端な表現）だけで正答が分かってしまわないか\n"
        '{"fact_ok":true/false,"alt_correct":[番号],"ambiguous":true/false,"plain_ok":true/false,'
        '"guessable":true/false,"severity":"none|minor|major","issues":["短く"],"suggestion":"短く"}', 1500))


def main():
    out = sys.argv[1]
    res = []
    for name, items in TESTS.items():
        paper = rv.paper_text(TASKS["chat1" if name == "test1" else "chat2"]["paper"].replace(".pdf", ""))
        for it in items:
            r = {"id": it["id"], "test": name, "goal": it["goal"], "difficulty": it["difficulty"], "correct": it["correct"][0]}
            r["with_paper"] = with_paper(it, paper)
            r["commonsense"] = commonsense(it)
            r["critique"] = critique(it, paper)
            r["paper_ok"] = r["with_paper"].get("selected") == r["correct"]
            r["common_hit"] = r["commonsense"].get("selected") == r["correct"]
            res.append(r)
            c = r["critique"]
            print(f"{it['id']} {it['difficulty']} 論文{'○' if r['paper_ok'] else '×'} 常識{'当' if r['common_hit'] else '外'}"
                  f"({r['commonsense'].get('confidence')}) 批評={c.get('severity')} 別解={c.get('alt_correct')} {c.get('issues')}", flush=True)
            json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
