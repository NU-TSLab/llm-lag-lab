"""Presentation figure for two concrete paired improvements under fixed labels."""
from pathlib import Path

from make_weekly_progress_figures import BLUE, INK, MUTED, TEAL, TEAL_BG, WHITE, line, one, pd, plt, rect

HERE=Path(__file__).resolve().parent
NESTED=HERE/'scoring_feature_classifier_search_verified'
OUT=NESTED/'発表図表'
STEM='図4_分類器変更とスペクトル追加の代表比較'


def main():
    main=pd.read_csv(NESTED/'LOPO_選定結果.csv')
    fixed=pd.read_csv(HERE/'scoring_feature_single_additions_verified/各特徴を1つ加えたときの結果.csv')
    repeat_m=pd.read_csv(HERE/'scoring_fixed_classifier_repeat/固定分類器_分割別の要約.csv')
    repeat_f=pd.read_csv(HERE/'scoring_repeated_feature_diagnostics/固定追加_反復の結果.csv')
    flux='活動区間のスペクトル変化量（補正前）'
    base1=one(main,scope='LOPO',method='uniform',mode='text',stage='従来LR・従来特徴')
    knn=one(main,scope='LOPO',method='uniform',mode='text',stage='分類器だけ選ぶ（従来特徴）')
    rr=one(repeat_m,method='uniform',mode='text',classifier='kNN')
    base2=one(fixed,scope='LOPO',method='linear',mode='fusion',feature='追加なし')
    ff=one(fixed,scope='LOPO',method='linear',mode='fusion',feature=flux)
    rf=one(repeat_f,method='linear',mode='fusion',feature=flux)
    scenes=[
        ('分類器だけを変更','均一4点／テキストのみ','ロジスティック回帰 → k近傍法',
         base1,knn,rr.baseline,rr.accuracy,int(rr.n),knn.middle_total),
        ('音声特徴を1つ追加','不正解率で加点／テキスト＋音声','スペクトル変化量を追加（分類器は固定）',
         base2,ff,rf.baseline_accuracy,rf.accuracy,int(rf.n_splits),ff.mid_total),
    ]
    f=plt.figure(figsize=(13.33,7.5),facecolor=WHITE)
    line(f,.05,.943,'理解度推定の探索結果',12,TEAL,'bold')
    line(f,.05,.867,'改善が見られた2つの条件',27,INK,'bold')
    line(f,.05,.787,'左右は採点方式が異なる。改善幅は、それぞれ同じ採点方式・同じ被験者で比較。',13,MUTED)
    for x,(title,grading,operation,a,b,old,new,n,mid) in zip([.05,.515],scenes):
        rect(f,x,.205,.435,.508,'#eef4f8','#dbe6ed',r=.013)
        line(f,x+.02,.663,title,17,TEAL,'bold')
        line(f,x+.02,.609,grading,13,INK,'bold')
        line(f,x+.02,.555,operation,11,MUTED)
        stat=[('28名LOPO',f'{a.correct}/28 → {b.correct}/28 名'),
              ('うち中理解度',f'{a.middle_correct}/{int(mid)} → {b.middle_correct}/{int(mid)} 名'),
              (f'22名学習・6名評価\n（{n:,}分割の平均）',f'{old:.1%} → {new:.1%}')]
        for i,(caption,value) in enumerate(stat):
            y=.468-i*.082
            line(f,x+.02,y,caption,10.5,INK)
            line(f,x+.408,y,value,16,TEAL,'bold',ha='right')
    rect(f,.05,.078,.90,.074,TEAL_BG,TEAL_BG,r=.011)
    line(f,.07,.114,'改善は同じ28名で確認したもの。新規被験者での再現は未確認。',13,TEAL,'bold')
    for name in [OUT/f'{STEM}.png',OUT/f'{STEM}.pdf']:
        if name.exists():raise FileExistsError(name)
    f.savefig(OUT/f'{STEM}.png',dpi=230,facecolor=WHITE)
    f.savefig(OUT/f'{STEM}.pdf',facecolor=WHITE)
    plt.close(f)


if __name__=='__main__':main()
