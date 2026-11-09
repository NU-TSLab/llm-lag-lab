"""Checkable separation certificate for impossible convex answer-probability pooling."""
from study import *
from scipy.optimize import linprog


def main():
    source = pd.read_csv(OUT / 'feasibility/person_diagnosis.csv')
    failures = source[(source.scope == 'old20_to_new8') &
                      (source.constraint == 'unrestricted') &
                      (source.family.isin(['fusion', 'fusion_activity'])) &
                      ~source.oracle_correct_possible]
    d = FollowData()
    engine = Engine(d)
    certificates, answers = [], []
    for row in failures.itertuples():
        person = d.people[row.participant_id]
        p = engine.raw(tuple(d.old), row.family)[d.person_rows[person]]
        truth = int(engine.py[person])
        rivals = [j for j in range(3) if j != truth]
        differences = p[:, [truth]] - p[:, rivals]
        # Minimize max_i sum_j lambda_j (p_i,true - p_i,rival_j).
        # A convex combination of rival margins bounds their minimum for ANY answer weights.
        result = linprog([0., 0., 1.], A_ub=np.c_[differences, -np.ones(6)],
                         b_ub=np.zeros(6), A_eq=[[1., 1., 0.]], b_eq=[1.],
                         bounds=[(0., 1.), (0., 1.), (None, None)], method='highs')
        assert result.success
        lam = result.x[:2]
        gaps = differences @ lam
        assert np.isclose(gaps.max(), row.maximum_true_class_margin, atol=1e-8)
        assert gaps.max() < -1e-8
        dominates = [LABELS[rivals[j]] for j in range(2) if (differences[:, j] < -1e-8).all()]
        certificates.append(dict(family=row.family, participant_id=row.participant_id,
            truth=LABELS[truth], rival_1=LABELS[rivals[0]], rival_2=LABELS[rivals[1]],
            lambda_1=lam[0], lambda_2=lam[1], upper_margin_bound=float(gaps.max()),
            individually_dominating_class=';'.join(dominates), checked=True))
        for q in range(6):
            answers.append(dict(family=row.family, participant_id=row.participant_id,
                question_id=f'q{q + 1}', p_low=p[q, 0], p_mid=p[q, 1], p_high=p[q, 2],
                separating_gap=gaps[q]))
    csv_new('feasibility/separation_certificates.csv', certificates)
    csv_new('feasibility/impossible_answer_probabilities.csv', answers)
    md_new('feasibility/重み変更不可_数学的確認.md',
        '対象は旧20名から追加8名への固定LR予測。正解を使う診断であり採用方式ではない。\n\n'
        '各回答の正解確率と他2クラス確率との差に対し、他クラス側の非負係数λ（和1）を線形計画法で求めた。'
        '全6回答でこの重み付き差が負なら、回答のどの非負重み（和1）でも差の最小値は正にならない。'
        'CSVのupper_margin_boundはその上界で、元の最大最小問題の値との一致も確認した。'
        'これは同じ回答確率を凸平均する処理に限る。元の音声の情報不足や別モデルの不可能性を証明しない。')
    print(pd.DataFrame(certificates).to_string(index=False))


if __name__ == '__main__':
    main()
