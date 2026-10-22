"""明確な無回答を除いた場合の探索的な感度分析。

元データや既存モデルは変更しない。旧20名のみで学習し、旧20名LOPOと
追加8名への固定適用を行う。除外は回答単位、評価は被験者単位。
"""
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

import compare as c

HERE = Path(__file__).resolve().parent

# 文字起こしを読んで、実質的な説明がない無回答のみを事前に列挙した。
# 正解ラベルにかかわらず、高・中理解度者の無回答も除く。
# 設問を復唱した後に「分からない」と言うだけの回答は含む。
# 不確かな推測・部分説明がある回答は含めない。
STRICT = {
    "P001": ["q6"],
    "P005": ["q3", "q6"],
    "P014": ["q3"],
    "P015": ["q2", "q6"],
    "P016": ["q2"],
    "P019": ["q3", "q6"],
    "P020": ["q2", "q3", "q4", "q6"],
    "P021": ["q3"],
    "P024": ["q3", "q5"],
    "P027": ["q3"],
    "P028": ["q2"],
    "P002": ["q2", "q3", "q5", "q6"],
    "P007": ["q3", "q5"],
    "P008": ["q2", "q5"],
    "P012": ["q2", "q3", "q5"],
    "P017": ["q3"],
    "P018": ["q2", "q3", "q6"],
    "P022": ["q3", "q4"],
}
STRICT_PAIRS = {(pid, q) for pid, questions in STRICT.items() for q in questions}
NOANSWER_PATTERN = re.compile(
    r"わから|分から|わかん|分かん|覚えて|思い出|知らな|記憶に|答えられ"
)


def with_transcripts():
    data = c.dataset()
    id_map = json.loads(
        (c.ROOT / "20261022/onset_fluency_validation/private/id_map.json").read_text()
    )
    reverse_ids = {anonymous: raw for raw, anonymous in id_map.items()}
    data["raw_id"] = data.participant_id.map(reverse_ids)
    original = pd.read_csv(c.ROOT / "transcriptions.csv")
    original["raw_id"] = original["ファイル名"].str.replace(
        r"_q[1-6]\.wav$", "", regex=True
    )
    original["question_id"] = original["ファイル名"].str.extract(r"_(q[1-6])\.wav$")
    original = original.rename(columns={"文字起こし": "old_transcription"})
    data = data.merge(
        original[["raw_id", "question_id", "old_transcription"]],
        on=["raw_id", "question_id"],
        how="left",
        validate="one_to_one",
    )
    data["transcription"] = data.transcription.fillna(data.old_transcription)
    assert data.transcription.notna().all()
    data["strict_noanswer"] = [
        (pid, q) in STRICT_PAIRS for pid, q in zip(data.participant_id, data.question_id)
    ]
    data["broad_phrase"] = data.transcription.map(
        lambda phrase: bool(NOANSWER_PATTERN.search(phrase))
    )
    assert data.strict_noanswer.sum() == len(STRICT_PAIRS)
    assert (data.loc[data.strict_noanswer, "broad_phrase"]).all()
    assert data.groupby("participant_id").strict_noanswer.sum().lt(6).all()
    return data


def predict(te, probabilities, training, aggregation, method, evaluation):
    out = []
    for pid in sorted(te.participant_id.unique()):
        person = te.participant_id.eq(pid).to_numpy()
        keep = np.ones(len(te), dtype=bool)
        if aggregation == "strict":
            keep = ~te.strict_noanswer.to_numpy()
        elif aggregation == "broad":
            keep = ~te.broad_phrase.to_numpy()
        selected = person & keep
        assert selected.any(), (pid, aggregation)
        p = c.m.aggregate(probabilities[selected])
        first = te[person].iloc[0]
        out.append(
            dict(
                evaluation=evaluation,
                training=training,
                aggregation=aggregation,
                method=method,
                participant_id=pid,
                true_label=first.true_label,
                predicted=c.LABELS[p.argmax()],
                used_answers=int(selected.sum()),
                excluded_answers=int(person.sum() - selected.sum()),
                **{f"p_{lab}":p[i] for i, lab in enumerate(c.LABELS)},
            )
        )
    return out


def main():
    data = with_transcripts()
    old = data[data.cohort.eq("old20")]
    new = data[data.cohort.eq("new8")]
    audit = data[[
        "cohort", "participant_id", "question_id", "strict_noanswer", "broad_phrase"
    ]].sort_values(["cohort", "participant_id", "question_id"])
    audit.to_csv(HERE / "nonanswer_exclusion_flags.csv", index=False, encoding="utf-8-sig")
    rows = []
    splits = [
        ("old20_LOPO", old[old.participant_id.ne(pid)], old[old.participant_id.eq(pid)])
        for pid in sorted(old.participant_id.unique())
    ] + [("old20_train_new8_test", old, new)]
    for evaluation, full_train, test in splits:
        for training in ["full", "remove_strict"]:
            train = full_train if training == "full" else full_train[~full_train.strict_noanswer]
            assert train.participant_id.nunique() == full_train.participant_id.nunique()
            text_prob, audio_prob, joint_prob, _ = c.fit_prob(train, test)
            for method, probabilities in [
                ("text", text_prob), ("audio", audio_prob), ("text_audio", joint_prob)
            ]:
                aggregations = ["all", "strict", "broad"] if training == "full" else ["all", "strict"]
                for aggregation in aggregations:
                    rows += predict(test, probabilities, training, aggregation, method, evaluation)
    predictions = pd.DataFrame(rows).sort_values(
        ["evaluation", "training", "aggregation", "method", "participant_id"]
    )
    predictions.to_csv(HERE / "nonanswer_exclusion_predictions.csv", index=False, encoding="utf-8-sig")
    metrics = []
    for (evaluation, training, aggregation, method), group in predictions.groupby(
        ["evaluation", "training", "aggregation", "method"]
    ):
        metrics.append(dict(
            evaluation=evaluation, training=training, aggregation=aggregation,
            method=method, excluded_answers=int(group.excluded_answers.sum()),
            **c.summarize(group.rename(columns={"predicted": "predicted"})),
        ))
    pd.DataFrame(metrics).to_csv(HERE / "nonanswer_exclusion_metrics.csv", index=False, encoding="utf-8-sig")
    base = predictions[(predictions.training == "full") & (predictions.aggregation == "all")]
    historical = pd.read_csv(HERE / "participant_predictions.csv")
    historical = historical[historical.method.isin(["text", "audio", "early"])].copy()
    historical.method = historical.method.replace({"early": "text_audio"})
    check = base.merge(
        historical[["evaluation", "participant_id", "method", "predicted"]],
        on=["evaluation", "participant_id", "method"],
        validate="one_to_one",
        suffixes=("", "_previous"),
    )
    assert len(check) == len(base) and (check.predicted == check.predicted_previous).all()
    print("除外候補", data[["strict_noanswer", "broad_phrase"]].sum().to_dict())
    print(pd.DataFrame(metrics)[[
        "evaluation", "training", "aggregation", "method", "excluded_answers",
        "correct", "n", "accuracy", "middle_recall", "confusion_matrix"
    ]].to_string(index=False))
    print("追加8名の個人別変化")
    z = predictions[predictions.evaluation.eq("old20_train_new8_test")]
    print(z[z.method.eq("text_audio")][[
        "participant_id", "true_label", "training", "aggregation", "predicted", "used_answers"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
