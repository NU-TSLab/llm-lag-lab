#!/usr/bin/env python3
"""合成回答の層化人手監査シート（CSV/Markdown）を作成する。"""

from __future__ import annotations

import csv
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "gemini_synthetic_learners_adjudicated.json"
JUDGE_PATH = BASE / "gemini_judge_adjudicated.json"
CSV_PATH = BASE / "human_audit_18.csv"
MD_PATH = BASE / "human_audit_18.md"

QUESTIONS = {
    "q1": {
        "text": "ペロブスカイト太陽電池が従来のシリコン型太陽電池と比べ、どのようなメリットがあるのでしょうか？",
        "key": "製造（低温・塗布・低コスト）、薄膜（高い光吸収）、軽量・柔軟・設置拡大の3系統。2系統以上なら高、正しい1系統なら中。",
    },
    "q2": {
        "text": "光で生じた電子と正孔が、強い加熱なしに室温で分離できる理由は何ですか？",
        "key": "高い誘電率により電子と正孔の引力が弱まり、エキシトンが自由電荷へ解離しやすい。中心機構があれば高、一部のみなら中。",
    },
    "q3": {
        "text": "ETLとHTLは、それぞれどの電荷を取り出して運ぶ層ですか？",
        "key": "ETLは電子、HTLは正孔を選択的に抽出・輸送する。両方正しければ高、一方のみ・説明不足なら中。",
    },
    "q4": {
        "text": "ペロブスカイト太陽電池が水に弱い理由を説明してください。",
        "key": "親水性の成分が水分と反応し、結晶構造が崩壊・分解して性能が下がる。原因と結果の因果があれば高、一部のみなら中または低。",
    },
    "q5": {
        "text": "ペロブスカイト太陽電池のヒステリシス現象とは何ですか？",
        "key": "I–V測定で順方向と逆方向の掃引曲線が一致しない現象。掃引方向まであれば高、測定値の不一致だけなら中。",
    },
    "q6": {
        "text": "鉛の代わりにスズを使う場合の技術的な弱点は何ですか？",
        "key": "Sn2+が酸素でSn4+へ酸化されやすく、欠陥・効率低下・安定性低下につながる。酸化と悪影響の因果があれば高。",
    },
}

# 各target_K×各質問から1件。既判定の境界例を優先して含める。
SELECTION = {
    ("low", "q1"): "SL003",
    ("low", "q2"): "SL005",
    ("low", "q3"): "SL004",
    ("low", "q4"): "SL002",
    ("low", "q5"): "SL003",
    ("low", "q6"): "SL004",
    ("mid", "q1"): "SL007",
    ("mid", "q2"): "SL006",
    ("mid", "q3"): "SL008",
    ("mid", "q4"): "SL007",
    ("mid", "q5"): "SL010",
    ("mid", "q6"): "SL009",
    ("high", "q1"): "SL011",
    ("high", "q2"): "SL012",
    ("high", "q3"): "SL013",
    ("high", "q4"): "SL014",
    ("high", "q5"): "SL014",
    ("high", "q6"): "SL015",
}

PREVIOUS_DECISIONS = {
    ("SL003", "q1"): ("mid", "正しいメリットを一つ答えているため部分理解。"),
    ("SL003", "q5"): ("mid", "I–V測定への理解はあるが掃引方向が不足。"),
    ("SL005", "q2"): ("low", "質問の中心である電荷分離機構に答えていない。"),
    ("SL007", "q1"): ("mid", "柔軟性・設置場所という正しい一系統を答えている。"),
}

EXTRA_BOUNDARY = ("SL001", "q4")


def join(values: list[str] | None) -> str:
    return "／".join(values or [])


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    judge = json.loads(JUDGE_PATH.read_text(encoding="utf-8"))
    answers = {
        (learner["synthetic_learner_id"], answer["question_id"]): (learner, answer)
        for learner in data["synthetic_learners"]
        for answer in learner["answers"]
    }
    evaluations = {
        (e["synthetic_learner_id"], e["question_id"]): e
        for e in judge["evaluations"]
    }

    rows = []
    for (target_k, question_id), learner_id in SELECTION.items():
        key = (learner_id, question_id)
        learner, answer = answers[key]
        evaluation = evaluations[key]
        previous = PREVIOUS_DECISIONS.get(key)
        rows.append({
            "audit_no": len(rows) + 1,
            "synthetic_learner_id": learner_id,
            "participant_target_K": target_k,
            "question_id": question_id,
            "question": QUESTIONS[question_id]["text"],
            "rubric_summary": QUESTIONS[question_id]["key"],
            "generated_text": answer["generated_text"],
            "planned_state": answer["planned_state"],
            "generator_final_answer_K": answer["final_answer_K"],
            "judge_predicted_K": evaluation["predicted_K"],
            "judge_confidence": evaluation["confidence"],
            "judge_reason": evaluation["judgment_reason"],
            "required_concepts_present": join(evaluation.get("required_concepts_present")),
            "required_concepts_missing": join(evaluation.get("required_concepts_missing")),
            "misconceptions": join(evaluation.get("misconceptions")),
            "previous_decision": previous[0] if previous else "",
            "previous_decision_reason": previous[1] if previous else "",
            "human_final_K": "",
            "naturalness_0_to_4": "",
            "adopt_yes_no": "",
            "human_reason": "",
            "reviewer": "",
            "review_date": "",
        })

    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    md = [
        "# 合成回答・人手監査シート（18件）",
        "",
        "## 使い方",
        "",
        "1. 回答者全体の低・中・高ではなく、ここに示す1回答の内容だけを判定する。",
        "2. `rubric_summary`と回答を読み、`human_final_K`へ low / mid / high を記入する。",
        "3. 自然さを0（非常に不自然）～4（自然）で記入する。",
        "4. 学習へ採用するならyes、修正・除外するならnoを記入し、理由を書く。",
        "5. 18件は低・中・高から各6件、q1～q6から各3件を選定している。",
        "",
        "判定目安: high＝中心概念と必要な因果を説明、mid＝一部は正しいが重要部分が不足、low＝中心概念がない・重大な誤り・無回答。",
        "",
    ]
    for row in rows:
        md.extend([
            f"## {row['audit_no']}. {row['synthetic_learner_id']}・{row['question_id']}（人物設定: {row['participant_target_K']}）",
            "",
            f"**質問:** {row['question']}",
            "",
            f"**判定要点:** {row['rubric_summary']}",
            "",
            f"> {row['generated_text']}",
            "",
            f"- 生成時の回答状態: `{row['planned_state']}`",
            f"- Judge判定: `{row['judge_predicted_K']}`（確信度 {row['judge_confidence']:.2f}）",
            f"- Judge理由: {row['judge_reason']}",
            f"- 含まれる必須概念: {row['required_concepts_present'] or 'なし'}",
            f"- 不足する必須概念: {row['required_concepts_missing'] or 'なし'}",
            f"- 誤概念: {row['misconceptions'] or 'なし'}",
        ])
        if row["previous_decision"]:
            md.extend([
                f"- 以前の暫定判断: `{row['previous_decision']}`",
                f"- 暫定判断理由: {row['previous_decision_reason']}",
            ])
        md.extend([
            "",
            "- 人間の最終判定（low / mid / high）: __________",
            "- 自然さ（0～4）: __________",
            "- 採用（yes / no）: __________",
            "- 判断理由: ________________________________________________",
            "- 確認者・日付: ____________________________________________",
            "",
        ])

    learner, answer = answers[EXTRA_BOUNDARY]
    evaluation = evaluations[EXTRA_BOUNDARY]
    md.extend([
        "## 追加確認例（18件の均衡抽出とは別枠）",
        "",
        f"### {EXTRA_BOUNDARY[0]}・{EXTRA_BOUNDARY[1]}",
        "",
        f"**質問:** {QUESTIONS[EXTRA_BOUNDARY[1]]['text']}",
        "",
        f"> {answer['generated_text']}",
        "",
        f"- Judge判定: `{evaluation['predicted_K']}`（確信度 {evaluation['confidence']:.2f}）",
        "- 暫定判断: `low`",
        "- 理由: 水分で劣化する結果だけで、親水性や結晶崩壊の理由を説明していない。",
        "- 人間の確認: __________",
        "",
    ])
    MD_PATH.write_text("\n".join(md), encoding="utf-8")
    print(CSV_PATH)
    print(MD_PATH)


if __name__ == "__main__":
    main()
