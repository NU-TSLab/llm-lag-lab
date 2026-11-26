"""Build presentation figures from the saved 20,000 matched holdout splits."""
from pathlib import Path

from make_weekly_progress_figures import (
    BLUE, INK, LINE, MUTED, TEAL, TEAL_BG, WHITE, PdfPages,
    line, one, pd, plt, rect, save,
)

HERE = Path(__file__).resolve().parent
REPEATED = HERE.parent / '20261112/repeated_holdout22_6'
SCORING = HERE.parent / '20261112/item_difficulty_weighting'
OUT = HERE / 'holdout_rescoring_figures'
LABELS = ['テキストのみ', '音声のみ', 'テキスト＋音声']
FAMILIES = ['text', 'audio', 'fusion']
MODELS = ['text', 'audio3', 'fusion3']
CLASSES = ['低', '中', '高']
PALE_BLUE = '#E4EDF5'
ORANGE = '#A14C26'


def pct(x):
    return f'{100*x:.1f}%'


def page(num, title, subtitle):
    f = plt.figure(figsize=(13.33, 7.5), facecolor=WHITE)
    line(f, .05, .942, f'図 {num}   |   理解度推定の検証', 13, TEAL, 'bold')
    line(f, .05, .866, title, 26, INK, 'bold')
    line(f, .05, .792, subtitle, 14, MUTED)
    return f


def footer(fig, claim, foot):
    rect(fig, .05, .105, .90, .101, TEAL_BG, TEAL_BG)
    line(fig, .07, .156, claim, 16, TEAL, 'bold')
    line(fig, .05, .056, foot, 10.5, MUTED)


def tidy(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis='both', length=0, pad=7, labelsize=11, labelcolor=MUTED)
    ax.set_axisbelow(True)


def holdout(summary, trials, out, bundle):
    n = len(trials[trials.family.eq('fusion')])
    f = page(1, '学習・評価の組み合わせを変えると、正解数も変わる',
             f'全28名を毎回「学習22名・評価6名」に分け、重複しない {n:,} 通りで比較（従来の採点）')
    line(f, .055, .713, '3方式の平均正解率', 18, INK, 'bold')
    line(f, .56, .713, '統合：評価6名のうち何人正解したか', 17, INK, 'bold')
    ax = f.add_axes([.19, .309, .293, .334])
    rows = [one(summary, family=k) for k in FAMILIES]
    ax.barh(range(3), [100*r.mean_accuracy for r in rows],
            color=['#718EA6', BLUE, TEAL], height=.50)
    for y, row in enumerate(rows):
        ax.text(100*row.mean_accuracy+2.4, y, pct(row.mean_accuracy),
                va='center', color=INK, fontsize=15, weight='bold')
    ax.set(xlim=(0, 100), ylim=(2.55, -.55), yticks=range(3),
           yticklabels=LABELS, xticks=[0, 25, 50, 75, 100])
    ax.set_xticklabels(['0', '25', '50', '75', '100%'])
    tidy(ax)
    ax.grid(axis='x', color=LINE, lw=.8)

    ax = f.add_axes([.604, .309, .335, .323])
    counts = trials[trials.family.eq('fusion')].correct.value_counts().reindex(range(7), fill_value=0)
    portions = counts / n * 100
    ax.bar(range(7), portions, color=[BLUE]*6 + [TEAL], width=.68)
    for x, y in portions.items():
        ax.text(x, y+1.4, f'{y:.1f}', ha='center', color=INK, fontsize=11)
    ax.set(xlim=(-.55, 6.55), ylim=(0, 54), xticks=range(7),
           yticks=[0, 20, 40], yticklabels=['0', '20', '40%'])
    ax.set_xticklabels([str(i) for i in range(6)]+['6人'])
    tidy(ax)
    ax.grid(axis='y', color=LINE, lw=.8)
    line(f, .606, .660, '全試行に占める割合（%）', 11, MUTED)
    footer(f, f'統合が平均で最も高い。一方、6人全員が正解したのは {counts.loc[6]:,} 回（{pct(counts.loc[6]/n)}）。',
           '同じ被験者の6回答は常に同じ側に入れた。20,000通りは同じ28名の組み替えで、新規被験者での評価ではない。')
    save(f, out, '図1_20000分割での精度とばらつき', bundle)


def labels(people, items, out, bundle):
    f = page(2, '難しい問題を重くすると、28名中12名のラベルが変わった',
             '全25問の合計は100点、低・中・高の境界は従来と同じ36点・56点。変えたのは1問ごとの配点。')
    line(f, .055, .710, '配点はどう変わったか', 18, INK, 'bold')
    line(f, .53, .710, '同じ28名がどの理解度に移ったか', 18, INK, 'bold')
    rect(f, .055, .328, .415, .317)
    line(f, .078, .600, '従来：どの問題も正解で4点', 14, INK, 'bold')
    line(f, .078, .540, '再採点：正答率が低い問題ほど高配点', 14, TEAL, 'bold')
    for y, q in [(.462, 1), (.394, 15)]:
        r = one(items, item=q)
        line(f, .078, y, f'問{q}　{int(r.n_correct)}／{int(r.n_people)}名が正解', 13, MUTED)
        line(f, .442, y, f'4点 → {r.points:.2f}点', 14, TEAL, 'bold', ha='right')

    ct = pd.crosstab(people['元クラスタ'], people['新クラスタ']).reindex(index=CLASSES, columns=CLASSES)
    change = int((people['元クラスタ'] != people['新クラスタ']).sum())
    assert change == 12 and ct.to_numpy().sum() == 28
    line(f, .563, .620, '従来', 12, MUTED, 'bold', ha='center')
    line(f, .753, .657, '再採点後', 12, TEAL, 'bold', ha='center')
    width, height = .088, .061
    for col, label in enumerate(CLASSES+['計']):
        line(f, .653+.098*col, .617, label, 13, INK, 'bold', ha='center')
    for i, label in enumerate(CLASSES+['計']):
        y = .564 - .076*i
        line(f, .563, y, label, 13, INK, 'bold', ha='center')
        for j in range(4):
            if i == 3 and j == 3:
                val = 28
            elif i == 3:
                val = int(ct.iloc[:, j].sum())
            elif j == 3:
                val = int(ct.iloc[i, :].sum())
            else:
                val = int(ct.iloc[i, j])
            moved = i < 3 and j < 3 and i != j and val > 0
            bg = '#F8EDE6' if moved else PALE_BLUE if i < 3 and i == j else '#F5F8FA'
            x = .653+.098*j
            rect(f, x-width/2, y-height/2, width, height, bg, bg, r=.006)
            line(f, x, y, f'{val}名', 14, ORANGE if moved else INK, 'bold' if val else 'regular', ha='center')
    footer(f, f'中から低へ{ct.loc["中", "低"]}名、高から中へ{ct.loc["高", "中"]}名。高は7名から2名に減った。',
           '全28名の正誤から配点を算出。平滑化した正答率の逆数を、全25問で計100点になるよう換算した。')
    save(f, out, '図2_配点と理解度ラベルの変化', bundle)


def performance(metrics, out, bundle):
    d = metrics[metrics.scope.eq('holdout22_6')]
    old = [one(d, scheme='original', model=k) for k in MODELS]
    new = [one(d, scheme='weighted_all28', model=k) for k in MODELS]
    f = page(3, '再採点で、中理解度を見分けやすくはならなかった',
             '同じ20,000分割・同じ特徴・同じ分類器で再学習。比較する正解ラベルだけを変更。')
    for xx, color, label in [(.055, BLUE, '従来の均一配点'), (.281, ORANGE, '正答率で重み付け')]:
        rect(f, xx, .699, .017, .023, color, color, r=.004)
        line(f, xx+.024, .711, label, 13, MUTED)
    for x, title, attr in [(.21, '全体の平均正解率', 'accuracy'),
                           (.664, '中理解度の識別率（Recall）', 'recall_mid')]:
        line(f, x, .642, title, 16, INK, 'bold')
        ax = f.add_axes([x, .288, .283, .302])
        for i, (a, b) in enumerate(zip(old, new)):
            for offset, row, color in [(-.16, a, BLUE), (.16, b, ORANGE)]:
                val = row[attr]*100
                ax.barh(i+offset, val, height=.25, color=color)
                ax.text(val+1.5, i+offset, pct(row[attr]), color=INK,
                        fontsize=11, ha='left', va='center')
        ax.set(xlim=(0, 100), ylim=(2.52, -.52), yticks=range(3),
               yticklabels=LABELS, xticks=[0, 25, 50, 75, 100])
        ax.set_xticklabels(['0', '25', '50', '75', '100%'])
        tidy(ax)
        ax.grid(axis='x', color=LINE, lw=.8)
    footer(f, f'統合の全体正解率：{pct(old[2].accuracy)} → {pct(new[2].accuracy)} ／ 中の識別率：{pct(old[2].recall_mid)} → {pct(new[2].recall_mid)}',
           '中の識別率＝正解ラベルが「中」の評価のうち「中」と推定した割合。採点変更で「中」に当たる被験者も変わる。')
    save(f, out, '図3_再採点前後の推定精度', bundle)


def main():
    summary = pd.read_csv(REPEATED/'summary.csv')
    trials = pd.read_csv(REPEATED/'trial_metrics.csv')
    splits = pd.read_csv(REPEATED/'splits.csv')
    metrics = pd.read_csv(SCORING/'metrics_final.csv')
    people = pd.read_csv(SCORING/'再採点_全28名.csv')
    items = pd.read_csv(SCORING/'問題別正答率と新配点.csv')
    assert len(splits) == 20000 and splits.test_people.map(lambda s: tuple(sorted(s.split(';')))).is_unique
    assert all(len(set(a.split(';'))) == 22 and len(set(b.split(';'))) == 6 and
               not (set(a.split(';')) & set(b.split(';'))) for a, b in zip(splits.train_people, splits.test_people))
    for family, model in zip(FAMILIES, MODELS):
        source = one(summary, family=family)
        existing = one(metrics, scope='holdout22_6', scheme='original', model=model)
        assert abs(source.mean_accuracy-existing.accuracy) < 1e-12
        assert len(trials[trials.family.eq(family)]) == 20000
    assert len(items) == 25 and abs(items.points.sum()-100) < 1e-8
    OUT.mkdir(exist_ok=False)
    with PdfPages(OUT/'進捗報告_20,000分割と再採点.pdf') as bundle:
        holdout(summary, trials, OUT, bundle)
        labels(people, items, OUT, bundle)
        performance(metrics, OUT, bundle)


if __name__ == '__main__':
    main()
