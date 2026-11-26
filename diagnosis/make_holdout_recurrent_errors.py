"""Check saved holdout predictions and generate presentation tables."""
import argparse
from pathlib import Path

from make_weekly_progress_figures import (
    BLUE, INK, LINE, MUTED, RED, RED_BG, TEAL, TEAL_BG, WHITE,
    PdfPages, line, np, one, pd, plt, rect, save,
)

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / '20261112/repeated_holdout22_6'
OUT = HERE / 'holdout_rescoring_figures'
FAMILIES = ['text', 'audio', 'fusion']
NAMES = {'text': 'テキストのみ', 'audio': '音声のみ', 'fusion': 'テキスト＋音声'}
CLASSES = ['低', '中', '高']
REPEATED_ERROR_RATE = .80


def show_rate(rate):
    # Do not round a near-perfect rate to an apparently exact 0% or 100%.
    return f'{rate:.2%}' if 0 < rate < .0005 or .9995 < rate < 1 else f'{rate:.1%}'


def recalculate():
    summary = pd.read_csv(SOURCE / 'participant_stability.csv')
    rows = []
    with np.load(SOURCE / 'predictions_and_models.npz', allow_pickle=False) as src:
        test = src['test_people']
        ids = src['person_ids']
        truth = src['truth']
        prediction = src['probabilities'].argmax(axis=-1)
        assert test.shape == (20_000, 6)
        assert prediction.shape == (20_000, 3, 6) and len(ids) == 28
        for person_i, pid in enumerate(ids):
            tested = test == person_i
            truth_i = truth[person_i]
            for f, family in enumerate(src['families']):
                s = one(summary, family=family, participant_id=pid)
                counts = np.bincount(prediction[:, f, :][tested], minlength=3)
                n = int(counts.sum())
                correct = int(counts[truth_i])
                wrong = n - correct
                rate = wrong / n
                assert CLASSES[truth_i] == s.truth and correct == s.correct and n == s.evaluations
                assert abs(rate - s.error_rate) < 1e-12
                others = counts.copy()
                others[truth_i] = 0
                j = others.argmax()
                rows.append(dict(family=family, participant=pid, truth=s.truth, score=int(s.official_score),
                                 n=n, correct=correct, wrong=wrong, error_rate=rate,
                                 low=int(counts[0]), mid=int(counts[1]), high=int(counts[2]),
                                 other=CLASSES[j] if wrong else '―', other_count=int(others[j])))
    data = pd.DataFrame(rows)
    assert data.groupby('family').n.sum().eq(120_000).all()
    return data


def page(tag, headline, detail):
    f = plt.figure(figsize=(13.33, 7.5), facecolor=WHITE)
    line(f, .05, .94, tag, 13, TEAL, 'bold')
    line(f, .05, .866, headline, 27, INK, 'bold')
    line(f, .05, .798, detail, 14, MUTED)
    return f


def footer(f, summary, foot):
    rect(f, .05, .096, .90, .089, TEAL_BG, TEAL_BG)
    line(f, .071, .141, summary, 15, TEAL, 'bold')
    line(f, .05, .052, foot, 10.5, MUTED)


def fusion_table(data, pdf):
    all_rows = data[data.family.eq('fusion')].sort_values(
        ['error_rate', 'participant'], ascending=[False, True])
    few = all_rows[all_rows.error_rate.ge(REPEATED_ERROR_RATE)]
    f = page('表1   |   繰り返し誤分類した被験者',
             '統合モデルでも5名の誤分類が繰り返された',
             '従来の採点・統合モデル。22名で学習し、評価6名にその人が含まれた回だけを集計。')
    x = [.114, .254, .394, .536, .660, .833]
    rect(f, .05, .663, .90, .072, '#E8EFF5', '#E8EFF5', r=.009)
    for cx, title in zip(x, ['被験者', '正解ラベル・得点', '評価回数', '誤分類回数', '誤分類率', '主な誤分類先（回数）']):
        line(f, cx, .699, title, 13, INK, 'bold', ha='center')
    for i, r in enumerate(few.itertuples()):
        y = .619 - .082*i
        bg = RED_BG if r.wrong == r.n else '#F4F7FA' if i % 2 == 0 else '#FBFCFD'
        rect(f, .05, y-.035, .90, .071, bg, bg, r=.006)
        cells = [r.participant, f'{r.truth}・{r.score}点', f'{r.n:,}回', f'{r.wrong:,}回',
                 f'{r.error_rate:.1%}', f'{r.other}（{r.other_count:,}回）']
        for j, val in enumerate(cells):
            line(f, x[j], y, val, 16, RED if j == 4 else INK,
                 'bold' if j in (0, 4) else 'regular', ha='center')
    next_rate = all_rows[all_rows.error_rate.lt(REPEATED_ERROR_RATE)].error_rate.max()
    footer(f, f'全回誤分類は2名。上位5名のうち4名が中理解度。残る23名の最大は{next_rate:.1%}。',
           '掲載基準：誤分類率80%以上（5回に4回以上）。同じ28名を組み替えた記述集計であり、有意差検定ではない。')
    save(f, OUT, '表1_統合モデルで誤分類が続いた被験者', pdf)


def comparison_table(data, pdf):
    d = data.pivot(index=['participant', 'truth', 'score', 'n'], columns='family', values='error_rate').reset_index()
    c = d[d[FAMILIES].max(axis=1).ge(REPEATED_ERROR_RATE)].sort_values(
        ['fusion', 'audio', 'text', 'participant'], ascending=[False, False, False, True])
    f = page('表2   |   入力方式ごとの見比べ',
             '誤分類が続く被験者は、入力方式によって異なる',
             'いずれかの方式で誤分類率80%以上だった被験者。分割は3方式共通。')
    x = [.116, .271, .399, .55, .711, .873]
    rect(f, .05, .676, .90, .054, '#E8EFF5', '#E8EFF5', r=.008)
    for cx, name in zip(x, ['被験者', '正解ラベル・得点', '評価回数'] + [NAMES[k] for k in FAMILIES]):
        line(f, cx, .703, name, 13, INK, 'bold', ha='center')
    for i, r in enumerate(c.itertuples()):
        y = .651 - .0323*i
        if i % 2 == 0:
            rect(f, .05, y-.015, .90, .0305, '#F4F7FA', '#F4F7FA', r=.002)
        for j, value in enumerate([r.participant, f'{r.truth}・{r.score}点', f'{r.n:,}回']):
            line(f, x[j], y, value, 12.3, INK, 'bold' if j == 0 else 'regular', ha='center')
        for j, family in enumerate(FAMILIES, 3):
            r_error = getattr(r, family)
            if r_error >= REPEATED_ERROR_RATE:
                rect(f, x[j]-.037, y-.014, .074, .028, RED_BG, RED_BG, r=.004)
            line(f, x[j], y, show_rate(r_error), 12.3,
                 RED if r_error >= REPEATED_ERROR_RATE else MUTED,
                 'bold' if r_error >= REPEATED_ERROR_RATE else 'regular', ha='center')
    counts = [sum(d[k].ge(REPEATED_ERROR_RATE)) for k in FAMILIES]
    footer(f, f'80%以上だった人数：テキストのみ{counts[0]}名 ／ 音声のみ{counts[1]}名 ／ 統合{counts[2]}名',
           '正解ラベルは従来の均一配点。色付きのセルは誤分類率80%以上。「評価回数」はその人が評価に入った回数。')
    save(f, OUT, '表2_入力方式別の被験者誤分類率', pdf)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh-generated', action='store_true',
                        help='Regenerate only the named tables and CSV from saved predictions')
    args = parser.parse_args()
    data = recalculate()
    targets = [OUT / f'{name}.{extension}' for name in
               ['表1_統合モデルで誤分類が続いた被験者', '表2_入力方式別の被験者誤分類率']
               for extension in ['pdf', 'png']]
    csv_name = OUT / '全28名_入力方式別_誤分類回数.csv'
    pdf_name = OUT / '進捗報告_被験者別の反復誤分類.pdf'
    if not args.refresh_generated and any(f.exists() for f in targets+[csv_name, pdf_name]):
        raise FileExistsError('既存の出力は上書きしません。')
    display = data.assign(方式=data.family.map(NAMES), 高頻度=data.error_rate.ge(REPEATED_ERROR_RATE),
                          全回誤分類=data.wrong.eq(data.n))
    export = {'participant': '被験者ID', '方式': '方式', 'truth': '正解ラベル', 'score': '筆記得点',
              'n': '評価回数', 'correct': '正解回数', 'wrong': '誤分類回数', 'error_rate': '誤分類率_0から1',
              'low': '低と推定した回数', 'mid': '中と推定した回数', 'high': '高と推定した回数',
              'other': '主な誤分類先', 'other_count': '主な誤分類先の回数', '高頻度': '誤分類率80%以上',
              '全回誤分類': '全回誤分類'}
    display[list(export)].rename(columns=export).to_csv(csv_name, encoding='utf-8-sig', index=False)
    with PdfPages(pdf_name) as pdf:
        fusion_table(data, pdf)
        comparison_table(data, pdf)


if __name__ == '__main__':
    main()
