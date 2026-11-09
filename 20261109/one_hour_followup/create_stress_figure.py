from study import *
from create_figures import plt, save


def main():
    frame = pd.read_csv(OUT / 'missing_answer/metrics.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    methods = [('confidence', '回答確率の確信度平均', '#1f77b4'),
               ('mean_logits', '線形スコアの均等平均', '#d98b22'),
               ('person_mean', '特徴を先に平均して学習', '#29945b')]
    questions = ['none', 'q1', 'q2', 'q3', 'q4', 'q5', 'q6']
    for ax, scope, title in zip(axes, ['all28_LOPO', 'old20_to_new8'],
                              ['全28名LOPO', '旧20名学習→追加8名']):
        for method, label, color in methods:
            z = frame[(frame.scope == scope) & (frame.family == 'fusion') & (frame.method == method)]
            values = z.set_index('absent_question').reindex(questions).correct.to_numpy()
            ax.plot(range(7), values, 'o-', label=label, color=color, linewidth=1.6)
        ax.set_xticks(range(7), ['6回答\n使用', 'q1\n欠落', 'q2\n欠落', 'q3\n欠落', 'q4\n欠落', 'q5\n欠落', 'q6\n欠落'])
        ax.set_title(title)
        ax.set_ylabel('正解人数（名）')
        ax.grid(axis='y', alpha=.25)
    axes[0].set_yticks(range(18, 25))
    axes[1].set_yticks(range(3, 8))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(.5, .06), fontsize=9)
    fig.suptitle('推論時に1回答が欠けた場合の感度')
    fig.text(.5, .015, '全条件LR C=0.1固定。学習・尺度化には6回答すべてを使用し、推論時だけ1回答を除いた。\n'
             '欠落させる質問を正解率で選ぶ手法ではない。追加8名は参照済みの診断群。', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .14, 1, .97))
    save(fig, '図6_推論時の一回答欠落_感度比較')


if __name__ == '__main__':
    main()
