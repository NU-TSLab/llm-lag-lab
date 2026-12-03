"""A small presentation figure for the reversal after speaker-reference correction."""
import sys
from inspect_audio import HERE, ROOT

sys.path.insert(0,str(ROOT/'diagnosis'))
from make_weekly_progress_figures import pd, plt, line, rect, WHITE, INK, MUTED, TEAL, BLUE


def make():
    out=HERE/'results';d=pd.read_csv(out/'旧28名と新規2名の特徴比較.csv').set_index('feature');b=pd.read_csv(HERE/'baseline_diagnostic/基準音声だけ変更した推定.csv')
    b=b[b.baseline_rule.eq('本人の通常音声')].set_index('pilot_id')
    f=plt.figure(figsize=(13.33,7.5),facecolor=WHITE)
    line(f,.055,.934,'口頭試問変更後の予備検証｜新規2名・各6回答',12,TEAL,'bold')
    line(f,.055,.851,'回答音声の傾向は、本人の基準音声で補正すると逆転',23,INK,'bold')
    line(f,.055,.775,'回答音声は6回答の平均。通常音声は各人の1本を既存の手法で測定。',11.5,MUTED)
    for x,feature,title,key,fmt in [(.055,'run_mean','平均連続発話時間','normal_run_mean',lambda v:f'{v:.2f} 秒'),(.518,'ratio','内部発話割合','normal_ratio',lambda v:f'{v:.1%}')]:
        rect(f,x,.217,.427,.482,'#eef5f7','#d9e9ec',r=.010)
        line(f,x+.019,.645,title,16,TEAL,'bold')
        for j,(pid,h) in enumerate([('N01','64点'),('N02','72点')]):line(f,x+.236+j*.110,.583,h,12,BLUE,'bold',ha='center')
        for k,(desc,items,style) in enumerate([
            ('回答音声',[d.loc[feature,'new_N01_mean'],d.loc[feature,'new_N02_mean']],fmt),
            ('通常音声（基準）',[b.loc['N01',key],b.loc['N02',key]],fmt),
            ('補正後の相対変化',[d.loc['relative_'+feature,'new_N01_mean'],d.loc['relative_'+feature,'new_N02_mean']],lambda v:f'{v:+.1%}'),
        ]):
            y=.516-k*.089
            line(f,x+.019,y,desc,10.5,INK)
            for j,v in enumerate(items):line(f,x+.236+j*.110,y,style(v),13,TEAL if k==2 else INK,'bold',ha='center')
    line(f,.055,.146,'同じ回答・同じモデルで基準音声だけを変えると判定が動いた。新しい試験の3段階精度ではない。',11.5,TEAL,'bold')
    line(f,.055,.089,'補正：回答値と本人の通常音声との差を、通常音声の値と小さな安定化項の和で割る。',9.5,MUTED)
    for ext in ('png','pdf'):
        p=out/f'図_基準音声で傾向が逆転.{ext}';assert not p.exists();f.savefig(p,dpi=210,facecolor=WHITE)
    plt.close(f)


if __name__=='__main__':make()
