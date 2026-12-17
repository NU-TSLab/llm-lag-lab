"""Compact diverging-bar presentation of the five existing 10-person estimates."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main(formats=('png', 'pdf')):
    source = HERE / '選んだ5特徴_相関の数値_除外後10名のみ.csv'
    data = pd.read_csv(source)
    assert len(data) == 5 and data.n.eq(10).all()
    labels = data.label.tolist()
    i = data.feature.tolist().index('long_pause_fraction')
    labels[i] = '0.5秒以上のポーズが\n全ポーズ回数に占める割合'
    scores = data.rho.to_numpy()
    colors = np.where(scores < 0, '#ae552e', '#1d6683')
    y = np.arange(len(scores))

    plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(9.7, 3.8))
    fig.subplots_adjust(left=.337, right=.962, bottom=.208, top=.945)
    ax.set_xlim(-1.04, 1.04)
    ax.set_ylim(len(y) - .54, -.46)
    ax.set_yticks(y, labels=labels)
    ax.set_xticks([-1, -.5, 0, .5, 1], labels=['−1.0', '−0.5', '0', '0.5', '1.0'])
    ax.tick_params(axis='y', length=0, pad=10, labelsize=12, colors='#233640')
    ax.tick_params(axis='x', length=0, pad=6, labelsize=10, colors='#485862')
    ax.spines[['left', 'right', 'top']].set_visible(False)
    ax.spines.bottom.set_color('#b7c6cb')
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#dce5e8', linewidth=.75)
    ax.axvline(0, color='#526c76', linewidth=1.1)
    ax.barh(y, scores, height=.48, color=colors, edgecolor='none', zorder=3)
    for xpos, heading, color in [(.25, '−：専門条件で大きい', '#ae552e'),
                                 (.75, '＋：平易条件で大きい', '#1d6683')]:
        ax.text(xpos, 1.009, heading, transform=ax.transAxes, ha='center', va='bottom',
                fontsize=10, color=color)
    for p, score, color in zip(y, scores, colors):
        right = score >= 0
        ax.text(score + (.035 if right else -.035), p,
                f'{score:+.3f}'.replace('-', '−').replace('+', '＋'),
                ha='left' if right else 'right', va='center', color=color,
                fontsize=12, weight='bold', zorder=4)
    ax.set_xlabel('相関係数 ρ', fontsize=11, labelpad=5, color='#354b56')
    for suffix in formats:
        fig.savefig(HERE / f'選んだ5特徴_除外後10名_簡潔版.{suffix}', dpi=280, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--format', choices=('png', 'pdf'))
    choice = parser.parse_args().format
    main((choice,) if choice else ('png', 'pdf'))
