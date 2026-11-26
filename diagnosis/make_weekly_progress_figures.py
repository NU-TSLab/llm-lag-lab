"""Presentation-ready Japanese charts for 2026-11-20 to 26, from recorded results."""
import argparse
import ast
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

INK='#142C46'; MUTED='#486077'; BLUE='#215D85'; TEAL='#00776F'; RED='#A83F37'
LINE='#D9E3EB'; LIGHT='#F1F6FA'; TEAL_BG='#E7F4F0'; RED_BG='#FAEFED'; WHITE='#FFFFFF'
# Use vector glyph outlines in the PDF to avoid a CID/CFF font-subset mismatch
# for the locally installed Noto CJK OpenType collection.
plt.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'pdf.fonttype':3,'axes.unicode_minus':False})


def line(fig,x,y,label,size=18,color=INK,weight='regular',ha='left',va='center'):
    return fig.text(x,y,label,ha=ha,va=va,fontsize=size,color=color,weight=weight,linespacing=1.4)


def rect(fig,x,y,w,h,fill=LIGHT,edge=LINE,r=.014):
    p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',transform=fig.transFigure,
                     facecolor=fill,edgecolor=edge,linewidth=1.1,zorder=-1)
    fig.patches.append(p)


def canvas(title,subtitle):
    fig=plt.figure(figsize=(13.33,7.5),facecolor=WHITE)
    line(fig,.05,.943,'研究進捗   |   11月20日〜26日',12,TEAL,'bold')
    line(fig,.05,.866,title,28,INK,'bold')
    line(fig,.05,.794,subtitle,15,MUTED)
    return fig


def takeaway(fig,s,note):
    rect(fig,.05,.105,.90,.104,TEAL_BG,TEAL_BG)
    line(fig,.072,.158,s,17,TEAL,'bold')
    line(fig,.05,.055,note,10.5,MUTED)


def save(fig,out,stem,bundle):
    fig.savefig(out/f'{stem}.png',dpi=180,facecolor=WHITE)
    fig.savefig(out/f'{stem}.pdf',facecolor=WHITE)
    bundle.savefig(fig,facecolor=WHITE)
    plt.close(fig)


def p(x):return f'{100*x:.1f}%'


def one(d,**keys):
    u=d
    for k,v in keys.items():u=u[u[k].eq(v)]
    assert len(u)==1,keys
    return u.iloc[0]


def figures(out,bundle):
    exclusion=pd.read_csv(HERE/'pre_split_exclusion/summary_by_combination.csv',keep_default_na=False)
    grid=pd.read_csv(HERE/'answer_subset_exhaustive/除外数別_最低最高.csv')
    onset=pd.read_csv(HERE/'full_content_onset_results/全体評価.csv')
    timing=json.loads((HERE/'full_content_onset_results/manual_check_summary.json').read_text())
    audit=pd.read_csv(HERE/'common_audio_rule/確認済み回答_特徴の寄与.csv')
    gate=pd.read_csv(HERE/'common_audio_rule/被験者別の判定.csv')
    grading=pd.read_csv(ROOT/'20261123/audio_subset_holdout/summary_all_conditions.csv')
    base=one(exclusion,model='fusion',n_excluded=0);removed=one(exclusion,model='fusion',n_excluded=5)
    f=canvas('5名を外すと、本当に分類は良くなったか？','テキスト＋音声の平均正解率。評価は各回6名、各条件で無作為に5,000回分割。')
    for x,title,sub,a,b,color,n0,n1,label in [
            (.05,'評価する人も変えた比較','評価対象：全28名から選ぶ → 5名を除いた23名から選ぶ',base.accuracy,removed.accuracy,BLUE,'全28名を対象','5名を対象外', '難しい人が評価に出なくなった'),
            (.515,'評価する6名をそろえた比較','評価対象：各回まったく同じ6名。変えたのは学習側だけ。',removed.matched_no_removal_accuracy,removed.accuracy,RED,'学習22名（5名を含む）','学習17名（5名を外す）','同じ人を評価すると少し悪化')]:
        rect(f,x,.285,.435,.435)
        line(f,x+.022,.664,title,19,INK,'bold')
        line(f,x+.022,.607,sub,11.4,MUTED)
        line(f,x+.107,.534,n0,12,MUTED,ha='center')
        line(f,x+.328,.534,n1,12,MUTED,ha='center')
        line(f,x+.107,.444,p(a),34,INK,'bold',ha='center')
        line(f,x+.215,.446,'→',27,color,'bold',ha='center')
        line(f,x+.328,.444,p(b),34,color,'bold',ha='center')
        line(f,x+.218,.348,label,15,color,'bold',ha='center')
    takeaway(f,'除外でモデルが良くなったとは言えない。主分析には28名全員を残す。',
             '候補5名の除外を示した図。同じ28名の組み替えであり、5,000人の独立した評価ではない。')
    save(f,out,'図1_被験者除外の見かけと実際',bundle)

    f=canvas('回答を減らしても、28名では6問使用を超えなかった','同じ学習済みモデルで、残した回答の確率を加重平均。全員から同じ設問を外した。')
    blue=grid[(grid.model=='fusion') & (grid.aggregation=='confidence')]
    assert len(blue)==12
    for left,scope,title,N,color in [(.19,'lopo','28名：1名ずつ学習から外して評価（LOPO）',28,BLUE),
                                     (.615,'old20_new8','旧20名で学習 → 追加8名で評価',8,TEAL)]:
        d=blue[blue.scope==scope].sort_values('n_excluded');b=int(d.iloc[0].baseline_correct)
        ax=f.add_axes([left,.293,.277,.382]);ax.set_xlim(0,N);ax.set_ylim(5.5,-.5)
        ax.set_xticks(np.linspace(0,N,5,dtype=int));ax.set_yticks(range(6));ax.tick_params(axis='both',length=0,labelcolor=MUTED,labelsize=11,pad=5)
        taps=[]
        for rr in d.itertuples():
            kk=rr.n_excluded;taps.append(f'除外 {kk}問   ({rr.n_patterns}通り)')
            ax.plot([rr.min_correct,rr.max_correct],[kk,kk],lw=5 if kk else 2,color=color,solid_capstyle='round',zorder=3)
            ax.scatter([rr.min_correct,rr.max_correct],[kk,kk],s=40,color=color,zorder=4)
            val=str(rr.min_correct) if rr.min_correct==rr.max_correct else f'{rr.min_correct}〜{rr.max_correct}'
            line(f,left+.292,.293+.382*(5.5-kk)/6,f'{val}',13,INK,'bold')
        ax.set_yticklabels(taps if scope=='lopo' else ['']*6);ax.grid(axis='x',color=LINE,lw=.8,zorder=0)
        ax.axvline(b,color=MUTED,linewidth=1.2,linestyle='--',zorder=2)
        for spine in ax.spines.values():spine.set_visible(False)
        line(f,left,.726,title,14,INK,'bold');line(f,left+.292,.690,'範囲',10.5,MUTED)
        line(f,left+.126,.235,f'正解人数（最大 {N}人）',12,MUTED,ha='center')
    takeaway(f,'追加8名では最高6人になったが、28名でも良くなる設問の組み合わせは確認できなかった。',
             '点・棒は各除外数における最小〜最大。点線は6問すべての成績。全62通りを比較。追加8名の最高値は結果を見て選んだ探索値。')
    save(f,out,'図2_設問を外した全62通り',bundle)

    example=audit[audit.is_paper_reference].query('scope == "old20_new8" and participant_id == "P012" and question_id == "q2"');assert len(example)==1
    a=example.iloc[0];rule='brief_nopause_2s_neutral_ratio'
    g=one(gate,scope='old20_new8',participant_id='P012',rule=rule)
    raw=one(gate,scope='old20_new8',participant_id='P012',rule='fusion_baseline')
    assert int(raw.pred)==2 and int(g.pred)==int(g.true)==0
    f=canvas('短く途切れない回答が「高」へ判定を押すことがある','P012のq2：人が聞いて「説明が不十分」と確認した回答。被験者の筆記ラベルは「低」。')
    x=.05;rect(f,x,.352,.265,.365)
    line(f,x+.022,.664,'① 音声で測った値',18,INK,'bold')
    line(f,x+.022,.578,f'{a.activity_s:.2f} 秒',29,INK,'bold');line(f,x+.022,.518,'音声活動を検出した時間',12,MUTED)
    line(f,x+.022,.454,f'{a.raw_internal_ratio:.0%}',29,BLUE,'bold');line(f,x+.022,.394,'内部発話割合：区間内に間がない',12,MUTED)
    line(f,.337,.54,'→',25,BLUE,'bold',ha='center')
    x=.36;rect(f,x,.352,.305,.365)
    line(f,x+.022,.664,'② この回答での「高」予測',18,INK,'bold')
    line(f,x+.081,.562,'従来',12,MUTED,ha='center');line(f,x+.225,.562,'割合の影響を抑えた後',11,MUTED,ha='center')
    line(f,x+.081,.486,p(a.fusion_p_high),25,RED,'bold',ha='center');line(f,x+.147,.488,'→',19,MUTED,ha='center')
    line(f,x+.225,.486,p(a.zero_ratio_relative_p_high),25,TEAL,'bold',ha='center')
    line(f,x+.022,.400,'この回答の予測確率を比較',12,MUTED)
    line(f,.685,.54,'→',25,BLUE,'bold',ha='center')
    x=.705;rect(f,x,.352,.245,.365)
    line(f,x+.022,.664,'③ 6問をまとめた判定',17,INK,'bold')
    line(f,x+.120,.523,'高  →  低',30,TEAL,'bold',ha='center')
    line(f,x+.120,.449,'誤分類 → 正解',14,MUTED,ha='center')
    line(f,x+.120,.393,'同じルールを該当する回答に適用',10.5,MUTED,ha='center')
    line(f,.05,.268,'一方、同じ共通ルールを使ったP002・P022は「高」から「低」へ変わっただけ。正解の「中」には戻らなかった。',14,INK)
    takeaway(f,'誤って「高」へ押すことと、「低」と「中」を区別できないことは別の問題。',
             '旧20名で学習→追加8名を評価。①はVADの検出値。②は内部発話割合の項だけを学習側の基準値に戻した診断。')
    save(f,out,'図3_短い回答が高判定に与えた影響',bundle)

    opt=one(onset,scope='lopo',model='fusion',variant='content_raw');ob=one(onset,scope='lopo',model='fusion',variant='vad_first_relative_existing')
    t1=one(onset,scope='old20_new8',model='fusion',variant='content_raw');t0=one(onset,scope='old20_new8',model='fusion',variant='vad_first_relative_existing')
    f=canvas('回答開始の時刻は聴取に近づいたが、分類は改善しなかった',
             '最初に音を検出した時刻を、文字起こしから求めた「説明を話し始めた時刻」に置き換えて比較。')
    x=.05;rect(f,x,.316,.355,.398)
    line(f,x+.024,.655,'① 時刻はどれだけずれたか',19,INK,'bold')
    line(f,x+.024,.595,f'人が説明開始を確認できた{timing["human_content_n"]}回答',13,MUTED)
    line(f,x+.025,.500,f'{timing["comparable_content_vad_interval_median_error"]:.2f}秒',31,INK,'bold')
    line(f,x+.173,.506,'→',23,TEAL,'bold',ha='center')
    line(f,x+.204,.500,f'{timing["comparable_content_estimated_interval_median_error"]:.2f}秒',31,TEAL,'bold')
    line(f,x+.025,.402,'聴取時刻の範囲からのずれの中央値',12,MUTED)
    x=.43;rect(f,x,.316,.52,.398)
    line(f,x+.024,.655,'② 正しく分類できた人数',19,INK,'bold')
    line(f,x+.024,.569,'28名を1名ずつ評価',14,MUTED)
    line(f,x+.276,.567,f'{int(ob.correct)} → {int(opt.correct)} / {int(ob.n)}人',24,RED,'bold')
    line(f,x+.024,.463,'旧20名で学習、追加8名を評価',14,MUTED)
    line(f,x+.276,.461,f'{int(t0.correct)} → {int(t1.correct)} / {int(t0.n)}人',24,RED,'bold')
    line(f,x+.024,.373,'通常会話による個人差補正：現行はあり、説明開始はなし。',11.5,MUTED)
    takeaway(f,'今回の自動推定による一律置き換えは採用しない。次は、回答で説明した要点を測る。',
             '原データ28名・168回答。開始候補は141件、説明なしと判定した27件は欠損。旧群は保存済み時刻、追加群は再抽出。')
    save(f,out,'図4_開始時刻の測定と分類成績',bundle)

    un=one(grading,scope='train27_test1',scheme='original',model='fusion_01');wt=one(grading,scope='train27_test1',scheme='weighted_all28',model='fusion_01')
    def mid(row):
        cm=np.asarray(ast.literal_eval(row.cm));return f'{cm[1,1]}/{cm[1].sum()}人'
    f=canvas('今週分かったこと：中理解度の誤分類を切り分けた','既存の28名・168回答で検証。高い数値を探すだけでなく、評価条件をそろえて原因を確認。')
    heads=[('変えたもの',.067),('得られた結果',.227),('判断・次に調べること',.640)]
    rect(f,.05,.672,.90,.062,INK,INK,r=.008)
    for label,x in heads:line(f,x,.702,label,14,WHITE,'bold')
    rows=[('採点方法',f'全体は両方 {int(un.correct)}/{int(un.n)}人。\n「中」は均一配点 {mid(un)}、難易度加重 {mid(wt)}。','全体の正解率だけでなく、\n「中」の正解人数も示す。'),
          ('被験者の除外',f'同じ6名を評価し、学習側で5名を\n含む {p(removed.matched_no_removal_accuracy)} → 外す {p(removed.accuracy)}。','誤分類しやすいだけで\n被験者を除かない。'),
          ('設問の除外','全62通り。28名の評価では\n6問使用の23/28人を超えなかった。','特定の設問を一律に外さず、\n個人ごとの誤りの分析に使う。'),
          ('発話割合','短い回答でも発話の途中に間がなく、\n「高」への誤判定を後押しする例があった。','話し方の滑らかさと、\n説明の内容を区別する。'),
          ('説明開始の時刻',f'聴取との差は縮小。分類では\n28名LOPOが {int(ob.correct)} → {int(opt.correct)}人に低下。','時刻の一律置き換えはしない。\n次は説明できた要点を測る。')]
    for i,(label,a,b) in enumerate(rows):
        y=.672-(i+1)*.106
        rect(f,.05,y,.90,.102,LIGHT if i%2==0 else WHITE,LINE,r=.005)
        line(f,.067,y+.051,label,14.5,BLUE,'bold');line(f,.227,y+.051,a,14,INK);line(f,.640,y+.051,b,13.5,INK)
    line(f,.05,.076,'異なる採点方法では正解ラベルも変わる。追加8名はすでに分析に使用しており、未使用の最終評価群ではない。',11,MUTED)
    save(f,out,'表1_今週の検証結果と次の方針',bundle)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE/'weekly_progress_figures');ap.add_argument('--refresh-generated',action='store_true')
    args=ap.parse_args();o=args.out.resolve()
    if o==HERE or not o.is_relative_to(HERE):ap.error('Use an unused subdirectory of diagnosis/')
    o.mkdir(parents=True,exist_ok=args.refresh_generated)
    with PdfPages(o/'進捗報告_図表まとめ.pdf',metadata={'Title':'研究進捗・図表集（11月20日〜26日）'}) as bundle:
        figures(o,bundle)
