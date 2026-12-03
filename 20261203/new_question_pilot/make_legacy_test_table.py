"""Render the supplied legacy paper test audit as a slide-ready PNG."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'diagnosis'))
from make_weekly_progress_figures import plt, line, rect, INK, MUTED, BLUE, TEAL, RED, LIGHT, TEAL_BG, RED_BG, LINE, WHITE


ROWS = [
    ('読解資料から\n想定正答を特定できる', '25/25問', '資料にない知識が必須の問題は\n見当たらなかった'),
    ('用語・数値・材料名を\n思い出せば答えられる', '18/25問（72%）', '理由を説明できなくても、\nこの18問だけで72点分あった'),
    ('理由・因果関係を問う', '7/25問（28%）', '資料中の説明を選ぶ形式で、\n自分の言葉で説明できるかは測っていない'),
    ('知識を初めて見る状況に\n応用させる', '0/25問', '高理解度者に期待する「知識を使って判断する力」を\n直接測れていない'),
    ('別の設問から正答が分かる', '少なくとも2問', '問2に問25の厚み、問18に問19の価数の\n答えが含まれていた'),
]


def main():
    out = HERE / 'progress_figures' / '表_従来のペーパーテストの設問評価.png'
    if out.exists():
        raise FileExistsError(out)
    f = plt.figure(figsize=(13.33, 7.5), facecolor=WHITE)
    line(f, .05, .940, '新版テストの予備検証   |   背景資料', 12, TEAL, 'bold')
    line(f, .05, .865, '従来のペーパーテストの設問評価', 26, INK, 'bold')
    line(f, .05, .798, '読解資料と従来版の25問を照合し、各設問が何を測っているかを確認。', 13, MUTED)
    bounds = [.05, .327, .532, .954]
    for j, label in enumerate(['評価した点', '結果', '何が分かったか']):
        x, end = bounds[j:j+2]
        rect(f, x, .667, end-x-.005, .079, BLUE, BLUE, .008)
        line(f, (x+end-.005)/2, .707, label, 14, WHITE, 'bold', ha='center')
    for i, row in enumerate(ROWS):
        y = .602-i*.105
        for j, value in enumerate(row):
            x, end = bounds[j:j+2]
            accent = (TEAL_BG, TEAL) if i not in (3, 4) else (RED_BG, RED)
            fill, color = accent if j == 1 else (LIGHT, INK)
            rect(f, x, y-.043, end-x-.005, .086, fill, WHITE if j == 1 else LINE, .007)
            line(f, (x+end-.005)/2 if j == 1 else x+.015, y, value,
                 16 if j == 1 else 12 if j == 2 else 12.9, color,
                 'bold' if j < 2 else 'regular', ha='center' if j == 1 else 'left')
    line(f, .05, .086, '注：設問間の手がかりの有無は、記憶・因果・応用の分類とは別の観点です。', 10.4, MUTED)
    f.savefig(out, dpi=200, facecolor=WHITE)
    plt.close(f)
    print(out)


if __name__ == '__main__':
    main()
