"""Compare confusion matrices on the same 20,000 participant holdouts."""
import ast
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from make_weekly_progress_figures import (
    BLUE, INK, MUTED, TEAL, TEAL_BG, WHITE,
    line, np, one, pd, plt, rect,
)

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / '20261112/item_difficulty_weighting'
PREVIOUS = HERE.parent / '20261112/repeated_holdout22_6'
OUT = HERE / 'holdout_rescoring_figures'
STEM = '図4_採点方式別の混同行列_20000分割'
SCHEMES = ['original', 'weighted_all28']
MODELS = ['text', 'audio3', 'fusion3']
MODEL_NAMES = ['テキストのみ', '音声のみ', 'テキスト＋音声']
CLASSES = ['低', '中', '高']
ORANGE = '#AF510E'
CMAP = LinearSegmentedColormap.from_list(
    'row_pct', ['#F1F6FA', '#C2DCE9', '#5898B6', '#1B5275', '#103452'],
)


def load():
    metrics = pd.read_csv(SRC / 'metrics_final.csv')
    matrices = {}
    with np.load(SRC / 'holdout22_6_predictions_ratio_final.npz', allow_pickle=False) as data, \
         np.load(PREVIOUS / 'predictions_and_models.npz', allow_pickle=False) as old:
        test = data['test_people']
        assert test.shape == (20_000, 6)
        assert np.array_equal(test, old['test_people'])
        assert np.array_equal(data['person_ids'], old['person_ids'])
        truth = data['truth']
        pred = data['probabilities'].argmax(axis=-1)
        assert np.array_equal(truth[:, 0], old['truth'][test])
        assert np.array_equal(pred[:, 0, :3], old['probabilities'].argmax(axis=-1))
        for s in SCHEMES:
            i = list(data['schemes']).index(s)
            for m in MODELS:
                j = list(data['models']).index(m)
                matrix = np.bincount((3*truth[:, i] + pred[:, i, j]).ravel(), minlength=9).reshape(3, 3)
                r = one(metrics, scope='holdout22_6', scheme=s, model=m)
                assert matrix.sum() == 120_000 and np.array_equal(matrix, ast.literal_eval(r.cm))
                assert np.isclose(matrix[1, 1]/matrix[1].sum(), r.recall_mid)
                matrices[s, m] = matrix
    return matrices


def heatmap(fig, bounds, mat):
    ax = fig.add_axes(bounds)
    ax.set(xlim=(0, 3), ylim=(3, 0))
    ax.axis('off')
    n = mat.sum(axis=1)
    for y in range(3):
        ax.text(-.09, y+.49, f'{CLASSES[y]}  {n[y]:,}件', va='center', ha='right',
                color=MUTED, fontsize=10.5, clip_on=False)
        for x in range(3):
            rate = mat[y, x] / n[y]
            accent = x == y == 1
            ax.add_patch(Rectangle((x+.013, y+.024), .974, .952, linewidth=0,
                                   facecolor=CMAP(rate)))
            if accent:
                ax.add_patch(Rectangle((x+.034, y+.064), .934, .875, linewidth=1.6,
                                       edgecolor=ORANGE, facecolor='none'))
            color = WHITE if rate >= .61 else INK
            ax.text(x+.5, y+.35, f'{rate:.1%}', color=color, ha='center', va='center',
                    fontsize=13, weight='bold')
            ax.text(x+.5, y+.70, f'{mat[y, x]:,}件', color=color, ha='center', va='center',
                    fontsize=9)


def render(matrices):
    f = plt.figure(figsize=(14.4, 8.1), facecolor=WHITE)
    line(f, .047, .954, '図4   |   理解度推定の検証', 12, TEAL, 'bold')
    line(f, .047, .898, '採点方式を変えると、どの理解度で誤りが増えたか', 26, INK, 'bold')
    line(f, .047, .840,
         '28名を毎回「学習22名・評価6名」に分け、同じ20,000分割で比較。行＝正解、列＝推定。',
         12.4, MUTED)
    xx, width = [.232, .633], .316
    for x, heading, detail, ink, bg in zip(
        xx, ['従来の採点', '正答率による再採点'], ['1問4点', '正答率が低い設問ほど高配点'],
        [BLUE, TEAL], ['#E8F0F6', '#E7F4F0'],
    ):
        rect(f, x, .724, width, .068, bg, bg, r=.008)
        line(f, x+width/2, .766, heading, 16, ink, 'bold', ha='center')
        line(f, x+width/2, .739, detail, 9, MUTED, ha='center')
        for j, label in enumerate(CLASSES):
            line(f, x+(j+.5)*width/3, .703, label, 12.5, INK, 'bold', ha='center')

    for row, (m, name) in enumerate(zip(MODELS, MODEL_NAMES)):
        y = .532 - .176*row
        rect(f, .047, y+.035, .125, .076, '#F0F6F9', '#F0F6F9', r=.007)
        line(f, .1095, y+.073, name, 12, INK, 'bold', ha='center')
        for x, s in zip(xx, SCHEMES):
            heatmap(f, [x, y, width, .146], matrices[s, m])

    old, new = [matrices[s, 'fusion3'] for s in SCHEMES]
    r_old, r_new = [m[1, 1]/m[1].sum() for m in (old, new)]
    rect(f, .047, .059, .902, .075, TEAL_BG, TEAL_BG, r=.009)
    line(f, .065, .097,
         f'橙枠：中理解度を正しく「中」と推定。テキスト＋音声では  {r_old:.1%} → {r_new:.1%}。',
         15, TEAL, 'bold')
    line(f, .047, .032,
         '各マスは正解クラス内の割合（各行を100%として色付け）と延べ件数。各行の母数は採点方式により異なる。',
         9.7, MUTED)
    return f


def main():
    result = render(load())
    for ext in ('png', 'pdf'):
        target = OUT / f'{STEM}.{ext}'
        if target.exists():
            raise FileExistsError(target)
    result.savefig(OUT / f'{STEM}.png', dpi=240, facecolor=WHITE)
    result.savefig(OUT / f'{STEM}.pdf', facecolor=WHITE)
    plt.close(result)


if __name__ == '__main__':
    main()
