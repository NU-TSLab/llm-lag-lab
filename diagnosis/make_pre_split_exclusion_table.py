"""Presentation table of accuracy ranges across pre-split exclusion sets."""
from pathlib import Path

from make_weekly_progress_figures import (
    BLUE, INK, MUTED, TEAL, TEAL_BG, WHITE, line, one, pd, plt, rect,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / 'holdout_rescoring_figures'
STEM = '事前除外人数別の平均正解率'
MODELS = ('text', 'audio', 'fusion')


def main():
    stats = pd.read_csv(HERE / 'pre_split_exclusion/ranges_by_count.csv')
    f = plt.figure(figsize=(13.33, 7.5), facecolor=WHITE)
    line(f, .05, .936, '被験者の事前除外の検証', 13, TEAL, 'bold')
    line(f, .05, .854, '除外人数別の平均正解率', 29, INK, 'bold')
    line(f, .05, .782, '28名のうち候補5名から除外対象を選び、除外後に学習用と評価用に分割。', 14, MUTED)
    layout = [(.05, .27), (.32, .21), (.53, .20), (.73, .22)]
    headers = ['除外人数（組み合わせ数）', 'テキストのみ', '音声のみ', 'テキスト＋音声']
    for j, ((left, width), title) in enumerate(zip(layout, headers)):
        fill = TEAL if j == 3 else BLUE
        rect(f, left+.002, .675, width-.004, .063, fill, fill, r=.006)
        line(f, left+width/2, .7065, title, 14, WHITE, 'bold', ha='center')
    for n in range(6):
        rows = [one(stats,n_excluded=n,model=m) for m in MODELS]
        combinations = int(rows[0].combinations)
        assert all(r.combinations == combinations for r in rows)
        values = [f'{n}名（{combinations}通り）']
        for r in rows:
            lo, hi = f'{r.min_accuracy:.1%}', f'{r.max_accuracy:.1%}'
            values.append(lo if combinations == 1 else f'{lo}〜{hi}')
        y = .633-.076*n
        for j, ((left,width), value) in enumerate(zip(layout,values)):
            fill = (TEAL_BG if n in (0,5) else '#F0F8F6') if j == 3 else (
                '#F0F5F9' if n % 2 == 0 else '#F7F9FB')
            rect(f, left+.002, y-.033, width-.004, .066, fill, fill, r=.005)
            line(f, left+width/2, y, value, 17, TEAL if j==3 else INK,
                 'bold' if j in (0,3) else 'regular', ha='center')
    line(f, .05, .141,
         '各組み合わせで5,000回分割（各回の評価は6名）。範囲は組み合わせ別の平均正解率の最小〜最大。',
         12, MUTED)
    line(f, .05, .092,
         '除外人数が変わると評価対象も変わるため、この表だけでは学習への除外効果は判断できない。',
         11.5, MUTED)
    for ext in ('png', 'pdf'):
        path = OUT / f'{STEM}.{ext}'
        if path.exists():
            raise FileExistsError(path)
    f.savefig(OUT/f'{STEM}.png', dpi=240, facecolor=WHITE)
    f.savefig(OUT/f'{STEM}.pdf', facecolor=WHITE)
    plt.close(f)


if __name__ == '__main__':
    main()
