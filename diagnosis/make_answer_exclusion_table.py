"""Render saved answer-subset results for the fixed text-plus-audio model."""
from pathlib import Path

from make_weekly_progress_figures import (
    BLUE, INK, MUTED, TEAL, TEAL_BG, WHITE, line, one, pd, plt, rect,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / 'holdout_rescoring_figures'
STEM = '設問除外数別の正解人数'


def main():
    data = pd.read_csv(HERE/'answer_subset_exhaustive/除外数別_最低最高.csv')
    data = data[(data.model == 'fusion') & (data.aggregation == 'confidence')]
    assert len(data) == 12
    f = plt.figure(figsize=(13.33, 7.5), facecolor=WHITE)
    line(f, .05, .937, '口頭試問6問の集約方法の検証', 13, TEAL, 'bold')
    line(f, .05, .853, '外す設問数によって、正解人数はどう変わるか', 27, INK, 'bold')
    line(f, .05, .781, 'テキスト＋音声モデルで、全員から同じ設問を外し、残った回答の予測確率を加重平均。', 14, MUTED)
    cols = [(.05,.155),(.205,.155),(.36,.285),(.645,.305)]
    heads = [('外す設問数',''),('組み合わせ数',''),('28名LOPO','1名ずつ外して評価'),
             ('旧20名で学習 → 追加8名を評価','既存モデルで追加群を推定')]
    for j, ((x,w),(title,detail)) in enumerate(zip(cols,heads)):
        bg = BLUE if j < 2 else TEAL
        rect(f,x+.002,.658,w-.004,.079,bg,bg,r=.007)
        line(f,x+w/2,.707 if detail else .697,title,14,WHITE,'bold',ha='center')
        if detail:
            line(f,x+w/2,.675,detail,9,WHITE,ha='center')
    for n in range(6):
        old = one(data,scope='lopo',n_excluded=n)
        new = one(data,scope='old20_new8',n_excluded=n)
        assert old.n_patterns == new.n_patterns == [1,6,15,20,15,6][n]
        assert (old.n,new.n) == (28,8)
        def show(r):
            a,b,d = int(r.min_correct),int(r.max_correct),int(r.n)
            return f'{a}/{d}名' if a == b else f'{a}〜{b}/{d}名'
        row = [f'{n}問',f'{int(old.n_patterns)}通り',show(old),show(new)]
        y = .619-.073*n
        for j, ((x,w),value) in enumerate(zip(cols,row)):
            bg = (TEAL_BG if j >= 2 else '#E4EDF4') if n==0 else ('#F4F7FA' if n % 2 else '#EDF3F7')
            rect(f,x+.002,y-.031,w-.004,.062,bg,bg,r=.005)
            line(f,x+w/2,y,value,17,TEAL if j>=2 and n==0 else INK,
                 'bold' if n==0 or j==0 else 'regular',ha='center')
    line(f,.05,.150,
         '各範囲は、外す設問の組み合わせによる正解人数の最小〜最大。0問は6問すべてを使った基準。',
         11.5,MUTED)
    line(f,.05,.096,
         'モデルの再学習はせず、集約だけを変更。追加8名の最高値は、結果を見た後の探索値。',
         11.5,MUTED)
    for ext in ('png','pdf'):
        if (OUT/f'{STEM}.{ext}').exists():
            raise FileExistsError(OUT/f'{STEM}.{ext}')
    f.savefig(OUT/f'{STEM}.png',dpi=240,facecolor=WHITE)
    f.savefig(OUT/f'{STEM}.pdf',facecolor=WHITE)
    plt.close(f)


if __name__ == '__main__':
    main()
