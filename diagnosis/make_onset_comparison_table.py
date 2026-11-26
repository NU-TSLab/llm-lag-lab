"""Table contrasting the full pipeline change with the isolated onset definition."""
from pathlib import Path

from make_weekly_progress_figures import (
    BLUE, INK, MUTED, RED, RED_BG, TEAL, TEAL_BG, WHITE, line, one, pd, plt, rect,
)

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'full_content_onset_results'
OUT = HERE / 'holdout_rescoring_figures'
STEM = '回答開始時刻の測り方と理解度推定の比較'
VARIANTS = ('vad_first_relative_existing', 'asr_first_raw_matched', 'content_raw')
SCOPES = ('lopo', 'old20_new8')


def main():
    metrics = pd.read_csv(SOURCE/'全体評価.csv').query("model == 'fusion'")
    pred = pd.read_csv(SOURCE/'全被験者の予測.csv').query("model == 'fusion'")
    changes = {}
    for scope in SCOPES:
        v = pred[(pred.scope == scope) & pred.variant.isin(VARIANTS)]
        p = v.pivot(index='participant_id', columns='variant', values='pred')
        assert len(p) == int(one(metrics, scope=scope, variant=VARIANTS[2]).n)
        assert p.notna().all().all()
        changes[scope] = int((p[VARIANTS[1]] != p[VARIANTS[2]]).sum())
    assert set(changes.values()) == {0}

    f = plt.figure(figsize=(13.33,7.5),facecolor=WHITE)
    line(f,.05,.936,'発声待ち時間の測定方法の検証',13,TEAL,'bold')
    line(f,.05,.854,'回答開始の測り方を変えると、推定は改善するか',26,INK,'bold')
    line(f,.05,.785,'口頭試問168回答で比較。下の数値はテキスト＋音声モデルで正しく分類した被験者数。',14,MUTED)
    columns=[(.05,.22),(.27,.31),(.58,.17),(.75,.20)]
    headers=[('比較条件',''),('使用した時刻（変更前 → 変更後）',''),
             ('28名LOPO','1名ずつ外して評価'),('追加8名','旧20名で学習して評価')]
    for (x,w),(title,detail) in zip(columns,headers):
        rect(f,x+.002,.657,w-.004,.08,BLUE,BLUE,r=.007)
        line(f,x+w/2,.703 if detail else .697,title,13,WHITE,'bold',ha='center')
        if detail:
            line(f,x+w/2,.672,detail,9.5,WHITE,ha='center')
    for row,(before,title,detail,from_label,to_label,fg,bg) in enumerate((
        (VARIANTS[0],'従来方式との比較','補正方法も異なる','音量検出で最初に拾った音',
         '→ 音声認識で推定した回答開始',RED,RED_BG),
        (VARIANTS[1],'時刻の定義だけの比較','音声認識・前処理を統一','音声認識で最初に認識した語',
         '→ フィラーなどを除いた回答開始',TEAL,TEAL_BG),
    )):
        y=.553-.179*row
        for j,(x,w) in enumerate(columns):
            fill=bg if j>=2 else '#F0F5F9'
            rect(f,x+.002,y-.075,w-.004,.15,fill,fill,r=.007)
        x,w=columns[0]
        line(f,x+w/2,y+.021,title,14,INK,'bold',ha='center')
        line(f,x+w/2,y-.022,detail,10.5,MUTED,ha='center')
        x,w=columns[1]
        line(f,x+.022,y+.022,from_label,12,INK)
        line(f,x+.022,y-.025,to_label,12,INK)
        for (x,w),scope in zip(columns[2:],SCOPES):
            a=one(metrics,scope=scope,variant=before)
            b=one(metrics,scope=scope,variant=VARIANTS[2])
            assert a.n==b.n
            line(f,x+w/2,y,f'{a.correct}/{a.n} → {b.correct}/{b.n}',17.5,fg,'bold',ha='center')
    rect(f,.05,.125,.90,.085,TEAL_BG,TEAL_BG,r=.008)
    line(f,.070,.168,'時刻の定義だけを変えた比較では、最終判定が変わった人は両方の評価で0名。',15,TEAL,'bold')
    line(f,.05,.067,'従来方式との差には補正方法などの違いも含まれるため、正解人数の低下を開始時刻だけの影響とは言えない。',10.7,MUTED)
    for ext in ('png','pdf'):
        if (OUT/f'{STEM}.{ext}').exists():
            raise FileExistsError(OUT/f'{STEM}.{ext}')
    f.savefig(OUT/f'{STEM}.png',dpi=240,facecolor=WHITE)
    f.savefig(OUT/f'{STEM}.pdf',facecolor=WHITE)
    plt.close(f)


if __name__=='__main__':
    main()
