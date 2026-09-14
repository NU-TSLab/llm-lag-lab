#!/usr/bin/env python3
"""人手監査で不採用となった4回答の修正候補と再監査票を作成する。"""

from __future__ import annotations

import csv
from datetime import date
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent
SOURCE = BASE / "gemini_synthetic_learners_adjudicated.json"
OUTPUT = BASE / "gemini_synthetic_learners_regenerated_v2.json"
AUDIT_CSV = BASE / "human_audit_regenerated_4.csv"
AUDIT_MD = BASE / "human_audit_regenerated_4.md"

REPLACEMENTS = {
    ("SL004", "q3"): {
        "generated_text": "ETLとHTLがそれぞれ何を運ぶ層なのか、ちょっと分かりません。",
        "planned_state": "no_answer",
        "final_answer_K": "low",
        "included_required_concepts": [],
        "missing_required_concepts": ["ETLによる電子輸送", "HTLによる正孔輸送"],
        "included_misconceptions": [],
        "generation_reason": "役割を思い出せない自然な無回答にし、資料閲覧直後に『勉強不足』と述べる不自然さを除いた。",
    },
    ("SL003", "q5"): {
        "generated_text": "ヒステリシスという言葉は覚えているんですけど、どういう現象かは分かりません。",
        "planned_state": "no_answer",
        "final_answer_K": "low",
        "included_required_concepts": [],
        "missing_required_concepts": ["I–V特性", "順方向・逆方向の掃引曲線の不一致"],
        "included_misconceptions": [],
        "generation_reason": "低理解度者として細かなI–V説明を避け、用語だけ記憶して内容を説明できない回答へ変更した。",
    },
    ("SL007", "q4"): {
        "generated_text": "水が入ると中の金属がさびて、電気を流せなくなるからです。",
        "planned_state": "misconception",
        "final_answer_K": "low",
        "included_required_concepts": [],
        "missing_required_concepts": ["親水性", "水素結合", "結晶構造の崩壊・分解"],
        "included_misconceptions": ["一般的な金属のさびが主因だと誤認している"],
        "generation_reason": "資料にない水素ガス爆発を除き、実回答傾向にもみられる一般的な金属腐食との混同へ変更した。",
    },
    ("SL009", "q6"): {
        "generated_text": "すみません、スズに変えたときの弱点はちょっと分からないです。",
        "planned_state": "no_answer",
        "final_answer_K": "low",
        "included_required_concepts": [],
        "missing_required_concepts": ["Sn2+からSn4+への酸化", "欠陥・効率・安定性の悪化"],
        "included_misconceptions": [],
        "generation_reason": "口頭試問として硬い『失念しました』を、自然な無回答表現へ変更した。",
    },
}

QUESTIONS = {
    "q3": "ETLとHTLは、それぞれどの電荷を取り出して運ぶ層ですか？",
    "q4": "ペロブスカイト太陽電池が水に弱い理由を説明してください。",
    "q5": "ペロブスカイト太陽電池のヒステリシス現象とは何ですか？",
    "q6": "鉛の代わりにスズを使う場合の技術的な弱点は何ですか？",
}

RUBRICS = {
    "q3": "ETL＝電子、HTL＝正孔。両方正しければhigh、一方のみならmid、役割不明・重大な誤りならlow。",
    "q4": "親水性、水分との反応、結晶崩壊・性能低下の因果。正しい一部ならmid、主因の誤解ならlow。",
    "q5": "I–V測定で順方向と逆方向の曲線が一致しない。測定不一致の一部理解ならmid、説明不能ならlow。",
    "q6": "Sn2+がSn4+へ酸化し、欠陥・効率・安定性を悪化させる。説明不能・別の原因のみならlow。",
}


def main() -> None:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    changed = []

    for learner in data["synthetic_learners"]:
        learner_id = learner["synthetic_learner_id"]
        plan_lookup = {
            p["question_id"]: p for p in learner.get("profile", {}).get("answer_plan", [])
        }
        for answer in learner["answers"]:
            key = (learner_id, answer["question_id"])
            if key not in REPLACEMENTS:
                continue
            old = {
                "generated_text": answer["generated_text"],
                "planned_state": answer["planned_state"],
                "final_answer_K": answer["final_answer_K"],
            }
            replacement = REPLACEMENTS[key]
            answer.update(replacement)
            answer["actual_character_count"] = len(answer["generated_text"])
            answer["planned_answer_K"] = answer["final_answer_K"]
            answer["final_answer_K_source"] = "human_feedback_regeneration_candidate"
            answer.pop("human_adjudication_reason", None)
            answer["regeneration_history"] = {
                "previous": old,
                "reason": replacement["generation_reason"],
                "status": "pending_human_reaudit",
                "version": 2,
                "date": "2026-09-14",
            }
            if answer["question_id"] in plan_lookup:
                plan_lookup[answer["question_id"]]["planned_state"] = replacement["planned_state"]
                plan_lookup[answer["question_id"]]["reason"] = replacement["generation_reason"]
            changed.append((learner, answer, old))

    if len(changed) != 4:
        raise RuntimeError(f"4件ではありません: {len(changed)}")

    data["generation_summary"]["regeneration_v2"] = {
        "source_file": str(SOURCE.resolve()),
        "changed_answers": 4,
        "status": "pending_human_reaudit",
        "date": "2026-09-14",
    }
    OUTPUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rows = []
    for learner, answer, old in changed:
        rows.append({
            "synthetic_learner_id": learner["synthetic_learner_id"],
            "participant_target_K": learner["target_K"],
            "question_id": answer["question_id"],
            "question": QUESTIONS[answer["question_id"]],
            "rubric_summary": RUBRICS[answer["question_id"]],
            "previous_text": old["generated_text"],
            "previous_rejection_reason": answer["generation_reason"],
            "regenerated_text": answer["generated_text"],
            "intended_answer_K": answer["final_answer_K"],
            "human_final_K": "",
            "naturalness_0_to_4": "",
            "adopt_yes_no": "",
            "human_reason": "",
            "reviewer": "",
            "review_date": "",
        })

    with AUDIT_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    md = [
        "# 再生成4回答・人手再監査シート",
        "",
        "4件はすべて確認待ちであり、まだ学習用として採用確定していない。",
        "",
    ]
    for index, row in enumerate(rows, 1):
        md.extend([
            f"## {index}. {row['synthetic_learner_id']}・{row['question_id']}（人物設定: {row['participant_target_K']}）",
            "",
            f"**質問:** {row['question']}",
            "",
            f"**判定要点:** {row['rubric_summary']}",
            "",
            "**修正前:**",
            "",
            f"> {row['previous_text']}",
            "",
            "**再生成後:**",
            "",
            f"> {row['regenerated_text']}",
            "",
            f"- 予定する回答判定: `{row['intended_answer_K']}`",
            "- 人間の最終判定（low / mid / high）: __________",
            "- 自然さ（0～4）: __________",
            "- 採用（yes / no）: __________",
            "- 判断理由: ________________________________________________",
            "- 確認者・日付: ____________________________________________",
            "",
        ])
    AUDIT_MD.write_text("\n".join(md), encoding="utf-8")
    print(OUTPUT)
    print(AUDIT_CSV)
    print(AUDIT_MD)


if __name__ == "__main__":
    main()
