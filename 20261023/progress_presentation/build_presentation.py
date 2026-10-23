"""既存CSVを用いた進捗発表資料の生成。学習・DB接続・外部送信は行わない。"""
from pathlib import Path
import json
import textwrap
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FIG = OUT / 'figures'
PRE = OUT / 'preview'
FIG.mkdir(exist_ok=True)
PRE.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Noto Sans CJK JP', 'font.size':12, 'axes.spines.top':False, 'axes.spines.right':False, 'pdf.fonttype':42})
NAVY='#16324F'; TEAL='#128C88'; ORANGE='#D66B3C'; GRAY='#607080'; LIGHT='#EFF4F8'
COLORS=[NAVY, '#91A4B8', TEAL]
metrics=pd.read_csv(ROOT/'20261022/evidence_based_improvement/metrics.csv')
content=pd.read_csv(ROOT/'20261023/oral_answer_content_audit/content_accuracy.csv')
agreement=pd.read_csv(ROOT/'20261023/oral_answer_content_audit/paper_content_agreement.csv')

def metric(ev, method):
    return metrics[(metrics.evaluation==ev)&(metrics.method==method)].iloc[0]

def savefig(fig, name):
    fig.savefig(FIG/f'{name}.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(FIG/f'{name}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)

# 図1：全数・分母を明示。旧群LOPOと追加群評価は別の評価である。
fig,axs=plt.subplots(1,2,figsize=(9,4.8),sharey=True)
for ax,ev,title in zip(axs,['old20_LOPO','old20_train_new8_test'],['旧20名：1名ずつ除外して評価','追加8名：旧20名で学習して評価']):
    rows=[metric(ev,m) for m in ['text','audio','early']]
    vals=[r.accuracy*100 for r in rows]
    ax.bar(['テキスト','音声','統合'],vals,color=COLORS,width=.65)
    for i,r in enumerate(rows):
        ax.text(i,vals[i]+2,f'{vals[i]:.1f}%\n({int(r.correct)}/{int(r.n)}名)',ha='center',fontsize=12)
    ax.set_title(title,fontsize=13,pad=18); ax.set_ylim(0,105)
    ax.yaxis.grid(True,alpha=.15); ax.set_axisbelow(True)
axs[0].set_ylabel('被験者単位の一致率（%）')
fig.text(.5,.01,'正解基準：ペーパーテスト総得点の低・中・高／専門語彙処理は再現性修正版V1',ha='center',fontsize=10)
fig.tight_layout(rect=[0,.05,1,1]); savefig(fig,'図1_被験者単位の比較')

fig,ax=plt.subplots(figsize=(7.5,4.6))
labels=['正解を維持','音声で改善','音声で悪化','不正解のまま']; values=[4,0,2,2]
ax.barh(labels,values,color=[TEAL,'#63AF92',ORANGE,GRAY]); ax.invert_yaxis()
for i,v in enumerate(values): ax.text(v+.08,i,f'{v}名',va='center',fontsize=15)
ax.set_xlim(0,5); ax.set_xticks(range(6)); ax.set_xlabel('被験者数（追加8名）')
ax.set_title('テキストのみ → テキスト＋音声',pad=15)
fig.tight_layout(); savefig(fig,'図2_音声追加による改善悪化')

row=agreement[agreement.cohort=='all28'].iloc[0]
cm=np.array(json.loads(row.confusion_matrix)); assert cm.sum()==140 and np.trace(cm)==76
fig,ax=plt.subplots(figsize=(6,5.2))
ax.imshow(cm,cmap='Blues',vmin=0,vmax=40)
for i in range(3):
    for j in range(3): ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=23,color='white' if cm[i,j]>23 else NAVY)
ax.set_xticks(range(3),['低','中','高']); ax.set_yticks(range(3),['低','中','高'])
ax.set_xlabel('ペーパーテスト設問別の仮ラベル'); ax.set_ylabel('口頭回答内容のAI暫定採点')
ax.set_title('ラベル間の一致：76/140回答（54.3%）',pad=16)
fig.text(.5,.01,'28名×5問。対応問題のないq3は除外。数値は回答件数。',ha='center',fontsize=10)
fig.tight_layout(rect=[0,.04,1,1]); savefig(fig,'図3_正解基準の対応')

rows=content[(content.training_target=='participant_total')&(content.evaluation=='old20_train_new8_test')]
if rows.empty:
    targets=content.training_target.unique().tolist()
    target=next(x for x in targets if x!='paper_proxy')
    rows=content[(content.training_target==target)&(content.evaluation=='old20_train_new8_test')]
rows=rows.set_index('model').loc[['text','audio','text_audio']]
assert rows.correct.tolist()==[27,15,18] and rows.n_answers.tolist()==[48,48,48]
fig,ax=plt.subplots(figsize=(7.4,4.6))
vals=rows.accuracy.to_numpy()*100
ax.bar(['テキスト','音声','統合'],vals,color=COLORS,width=.6)
for i,(_,r) in enumerate(rows.iterrows()): ax.text(i,vals[i]+2,f'{vals[i]:.1f}%\n({int(r.correct)}/48回答)',ha='center',fontsize=14)
ax.set_ylim(0,85); ax.set_ylabel('回答内容の暫定採点との一致率（%）')
ax.yaxis.grid(True,alpha=.15); ax.set_axisbelow(True)
fig.text(.5,.01,'旧20名で学習 → 追加8名の48回答。内容採点での再学習はしていない。',ha='center',fontsize=10)
fig.tight_layout(rect=[0,.05,1,1]); savefig(fig,'図4_回答単位の比較')

S=[]
def slide(title, lines, message, notes, seconds, fig=None, foot=''):
    S.append(dict(title=title,lines=lines,message=message,notes=notes,seconds=seconds,fig=fig,foot=foot))

slide('音声を加えると、理解度推定は改善するか',[
    '研究進捗報告｜2026年10月19日～23日',
    '追加8名への適用と、回答別の評価基準の点検',
    '今回の問い：以前の改善は別の被験者でも再現するか'],
    '音声追加の効果と、推定する対象のずれを検証した',
    '今回は、音声を加えることで理解度推定が改善するかを、追加で収集した8名のデータで検証した結果を報告します。以前の20名では音声を加えると成績が上がっていました。今回は、その関係が追加の被験者でも成り立つかを調べました。さらに、被験者全体の理解度と、一つ一つの口頭回答の内容が同じ基準で扱えるかも点検しました。',30)

slide('背景・目的：音声追加の効果を確かめる',[
    'テキスト：文章難易度と専門語彙難易度で推定',
    '音声：発声までの待ち時間・発話割合・連続発話時間を追加',
    '旧20名では改善したが、別の集団への適用は未確認',
    '確認事項① 追加8名でも改善するか',
    '確認事項② 誤推定は測定や正解基準と関係するか'],
    '専門語の多さ・話し方の滑らかさが、理解を表すかを点検',
    'テキストの方式では、文章の難しさと専門語彙の難しさを使って理解度を推定しています。ただし、専門語を使っていても内容が誤っている回答や、短くても正しい回答があります。そこで、発声までの時間や発話の続き方を加え、内容の表現だけでは判断しにくい違いを補えると考えました。今回の目的は、追加8名でもその効果が見られるか、見られない場合には測定や評価基準のどこに問題があるかを確かめることです。',45)

slide('方法①：旧20名で学習し、追加8名を判定',[
    '同じ資料・同じ口頭試問6問・同じ順番',
    '学習：旧20名・120回答（低7／中6／高7名）',
    '評価：追加8名・48回答（低5／中3／高0名）',
    '被験者の正解：ペーパーテスト総得点の3段階',
    'この比較の学習・条件選択に追加8名は使用しない'],
    '追加群への適用を検証。ただし完全未使用の最終評価ではない',
    '旧20名の120回答を学習に使い、追加8名の48回答を評価しました。資料と口頭試問は両群で同じです。被験者の正解ラベルは、これまでと同様にペーパーテスト総得点による低・中・高です。この比較では、追加8名をモデルの学習や条件選択に入れていません。ただし研究全体では既に追加8名の結果を確認しており、処理の修正も行っているため、完全に未使用の最終評価とは呼びません。また追加8名には高理解度者がおらず、高の識別性能は評価できません。',50)

slide('方法②：同じ分類器で3方式を比較',[
    'テキストのみ：文章難易度＋専門語彙難易度',
    '音声のみ：発声待ち時間＋内部発話割合＋連続発話時間',
    '統合：上記5特徴を一つの分類器へ入力',
    '分類器：正則化付き多クラスロジスティック回帰',
    '回答ごとに確率を算出 → 6回答を加重平均 → 被験者判定'],
    '通常会話音声で話者差、学習側の質問中央値で設問差を補正',
    '比較したのはテキストのみ、音声のみ、両方を合わせた三つです。音声では、録音開始から最初の音声活動までの時間、回答内部の発話割合、連続した発話区間の平均時間を使います。同じ人の通常会話音声との差で個人差を補正し、学習側の質問別中央値を引いて設問差も補正します。分類器は過学習を抑える正則化を設定したロジスティック回帰です。各回答の低・中・高の確率を求め、判定が明確な回答を強く反映する加重平均で、6回答から被験者の最終ラベルを出しました。',55,
    foot='固定仕様：L2正則化、クラス重みあり、C=0.1。欠損補完・尺度変換は学習側だけで算出。')

slide('結果①：旧群の改善は追加8名では再現せず',[
    '旧20名：統合で正解者が増加',
    '追加8名：テキストが最も高い',
    '全員「低」でも追加群は62.5%',
    '高理解度者は追加群に0名'],
    '追加8名：テキスト6/8名 → 統合4/8名',
    '被験者単位の結果です。旧20名を一人ずつ除外して評価した場合は、テキストが45%、音声が70%、統合が75%でした。一方、旧20名で学習して追加8名を判定すると、テキスト75%、音声37.5%、統合50%でした。旧群で見られた音声の改善効果は追加群では再現していません。追加群は低が5名なので、全員を低と判定しても62.5%になります。音声単独と統合は、この単純な判定も下回りました。ただし8名と少なく、1名の違いが12.5ポイントになるため、差の大きさは慎重に解釈します。',55,
    '図1_被験者単位の比較','V1修正後の比較。過去の探索的80%とは語彙処理が異なる。旧群LOPOと追加群評価も別手順。')

slide('結果②：音声は正しい判定を2名分覆した',[
    '改善：0名／悪化：2名',
    '低 → 高へ誤った人：1名',
    '中 → 低へ誤った人：1名',
    '確率融合：4/8名',
    '選択的融合：6/8名（改善なし）'],
    '音声の重みや利用条件を変えても、追加群で上積みは確認できず',
    '同じ8名の正誤がどう変わったかを確認しました。音声追加によって誤りが正しくなった人は0名、正しかった判定が誤りになった人は2名でした。低を高へ、中を低へ判定していました。これは、音声特徴がテキストの正しい判定を覆したという直接確認できる結果です。別々のモデルの確率を混ぜる方式や、テキストの判断が曖昧な時だけ音声を使う方式も試しましたが、前者は4名、後者は6名正解で、テキストを上回りませんでした。流暢さが高理解度を表す関係は、人によって異なる可能性があります。',50,
    '図2_音声追加による改善悪化','追加8名・被験者単位。方式の選択条件は旧20名内で決定。原因の断定ではなく、判定の変化を示す。')

slide('点検①：語彙スコアと音声測定を確認',[
    '語彙：同じ文章でもDBの採用値が変わる問題を確認',
    '採用規則を固定 → 168回答×3回でスコア差0',
    'テキスト：5/8 → 6/8名、統合：4/8名のまま',
    '発声待ち時間：質問終了からではなく、録音開始から測定',
    '息・フィラー・雑音、無音の区切り設定が値に影響'],
    '再現性は修正できたが、語彙処理だけでは統合の悪化を解消できず',
    '誤推定の原因を調べるため、入力値も点検しました。専門語彙の処理では、同じ語に複数の難易度がある際の採用規則が固定されておらず、同じ文章でも値が変わる問題がありました。規則を固定し、168回答を3回計算して値が一致することを確認しました。テキストは5名から6名正解になりましたが、統合は4名のままでした。また、従来の回答開始潜時は、実際には録音開始から最初の音声活動まででした。質問提示後の5秒は切られており、息やフィラーも影響するため、測定している時間の意味を明確にする必要があります。',55)

slide('方法③：回答ごとの正解基準を点検',[
    '① テスト設問の正誤を、対応する口頭問題へ割り当て',
    '② 文字起こしの内容をAIで3段階に暫定採点',
    '低：誤答・無回答／中：部分正答／高：中核を満たす正答',
    '内容採点：28名×6回答＝168回答',
    'ラベル比較：対応のないq3を除いた140回答'],
    '被験者全体の理解度と、一つの回答の内容正確性を区別する',
    '次に、正解として使っているラベルを点検しました。従来は被験者全体のテスト成績を、その人の各回答にも割り当てていました。しかし、一人の中にも答えられる問題と答えられない問題があります。そこで、ペーパーテストの設問別の正誤から口頭問題ごとの仮ラベルを作り、さらに168回答の文字起こしを内容だけで暫定採点しました。低は誤答や無回答、中は部分正答、高は中核を満たす正答です。二つのラベルの比較は、直接対応するテスト問題がない口頭問題3を除いた140回答で行いました。',50,
    foot='採点はAIの暫定判断。旧120回答の既存採点を再利用し、新48回答を追加。人間の確定採点ではない。')

slide('結果③：二つのラベルは54.3%の一致',[
    '一致：76/140回答',
    '不一致：64/140回答',
    'テストで正解でも、口頭で無回答',
    'テストで不正解でも、口頭で説明',
    '採点判断が必要な回答も残る'],
    '選択式テストの正誤を、口頭回答の正解ラベルへそのまま置き換えられない',
    'ペーパーテストから作った回答別ラベルと、口頭内容の暫定採点が一致したのは76件、54.3%でした。表の対角線が一致した件数で、対角線以外は食い違いです。テスト上は高でも口頭で分からないと答えた例や、テスト上は低でも口頭で必要な説明ができた例がありました。選択式で知識を選ぶことと、自分で説明することは、求める能力が同じではない可能性があります。ただしAI採点も確定正解ではないため、どちらが誤りかをこの結果だけで決めることはできません。',50,
    '図3_正解基準の対応','モデルの混同行列ではなく、異なる二つの採点方法の対応表。q3除外・140回答。')

slide('結果④：回答単位でも追加群の改善は見られず',[
    '追加8名の48回答を照合',
    'テキスト：27回答一致',
    '統合：18回答一致',
    '音声で改善7／悪化16回答',
    '内容採点による再学習は未実施'],
    '被験者単位の成功だけでは、各回答を正しく判定できたとはいえない',
    '既に保存していた各回答の予測を、口頭内容の暫定採点と照合しました。ここでモデルを学習し直したわけではありません。追加8名の48回答では、テキストが27件、音声が15件、統合が18件一致しました。テキストから統合への変化では、改善7件に対して悪化16件でした。回答単位でも追加群への音声追加は改善しませんでした。ただしモデルは被験者全体のテスト成績を学習しています。今回の内容採点とは目標が違うので、この値は回答内容を直接学習したモデルの性能ではなく、二つの基準のずれを調べた結果です。',55,
    '図4_回答単位の比較','正解基準：回答内容のAI暫定採点。被験者単位の75%・50%とは分母も評価対象も異なる。')

slide('考察：確認できたことと、原因の仮説',[
    '確認：旧群での改善が追加群には再現しなかった',
    '確認：音声の測定設定と、正解基準に不安定さがある',
    '仮説① 流暢さと理解度の関係に個人差・集団差がある',
    '仮説② 息・フィラーなどの誤検出が判定を変える',
    '仮説③ 被験者ラベルを各回答へ付ける学習にずれがある'],
    '音声が無関係とは断定できないが、現方式の安定した改善は示せない',
    '今回確認できたのは、旧群での改善が追加群では再現しなかったこと、測定方法と正解基準に問題が残ることです。原因としては、流暢さと理解度の関係の個人差、息などの誤検出、被験者全体のラベルと回答内容のずれが考えられます。ただし、どれがどの程度精度を下げたかは切り分けられていません。追加群が8名で高理解度者がいないこと、内容採点が暫定であることも限界です。したがって、音声が役立たないと結論するのではなく、現在の特徴と統合方法では安定した改善を確認できなかった、と報告します。',50)

slide('まとめ・次の検証と議論したい点',[
    '成果：追加群での性能低下と、評価基準のずれを具体化',
    '次① 内容採点の要確認57回答を人が確認する',
    '次② 発声・フィラー・息の区別と時間測定を固定する',
    '次③ 学習側だけで特徴と統合条件を選び、仕様を固定',
    '議論：主目的は被験者全体の理解度か、回答内容の正確性か'],
    '評価する対象を確定し、未調整の新規被験者で音声の追加効果を確認する',
    'まとめです。追加8名では、音声の追加による改善を確認できませんでした。また、回答別に確認することで、ペーパーテストと口頭回答の内容にはずれがあることが分かりました。次は、採点に確認が必要な57回答を人が点検し、音声の時間測定も固定します。その上で学習側だけで特徴と統合条件を決め、未調整の新規被験者に適用します。本日議論したいのは、研究の主目的を被験者全体の理解度に置くか、個々の回答の正確性に置くかです。この目的に合わせて、音声が何を補助するべきかを絞り込みたいと考えています。',50)

prs=Presentation(); prs.slide_width=Inches(13.333); prs.slide_height=Inches(7.5)
def rgb(h): return RGBColor.from_string(h.lstrip('#'))

def wrapped(txt,width): return '\n'.join(textwrap.wrap(txt,width=width,break_long_words=True,break_on_hyphens=False))

with PdfPages(OUT/'研究進捗発表_10月19日-23日.pdf') as pdf:
    for n,s in enumerate(S,1):
        page=prs.slides.add_slide(prs.slide_layouts[6])
        fig=plt.figure(figsize=(13.333,7.5),dpi=120)
        ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,13.333); ax.set_ylim(7.5,0); ax.axis('off')
        def box(x,y,w,h,color):
            sh=page.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
            sh.fill.solid(); sh.fill.fore_color.rgb=rgb(color); sh.line.fill.background()
            ax.add_patch(Rectangle((x,y),w,h,color=color,lw=0))
        def text(x,y,w,h,txt,size=22,color=NAVY,bold=False):
            sh=page.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
            tf=sh.text_frame; tf.word_wrap=False
            tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
            for k,line in enumerate(txt.split('\n')):
                p=tf.paragraphs[0] if k==0 else tf.add_paragraph(); p.text=line
                p.font.name='Noto Sans CJK JP'; p.font.size=Pt(size); p.font.bold=bold; p.font.color.rgb=rgb(color)
                p.space_before=Pt(0); p.space_after=Pt(0)
            ax.text(x,y,txt,fontsize=size,color=color,weight='bold' if bold else 'normal',va='top',linespacing=1.3)
        box(0,0,13.333,.12,TEAL)
        text(.55,.35,12.2,.6,s['title'],27,bold=True)
        text(.58,1.05,11,.35,'研究進捗｜10/19–10/23',12,GRAY)
        if s['fig']:
            for j,line in enumerate(s['lines']): text(.65,1.8+j*.7,4.4,.65,wrapped(line,19),19)
            imagefile=FIG/f"{s['fig']}.png"
            pixels=plt.imread(imagefile)
            scale=min(7.7/pixels.shape[1],4.15/pixels.shape[0])
            iw,ih=pixels.shape[1]*scale,pixels.shape[0]*scale
            page.shapes.add_picture(str(imagefile),Inches(5.0+(7.7-iw)/2),Inches(1.5+(4.15-ih)/2),width=Inches(iw),height=Inches(ih))
            iax=fig.add_axes([5/13.333,(7.5-5.65)/7.5,7.7/13.333,4.15/7.5]); iax.imshow(plt.imread(imagefile)); iax.axis('off')
        else:
            for j,line in enumerate(s['lines']):
                text(.7,1.75+j*.72,12,.62,line,22)
        box(.5,5.92,12.33,.64,LIGHT)
        text(.72,6.08,12,.45,s['message'],19,bold=True)
        if s['foot']: text(.65,6.74,12,.4,wrapped(s['foot'],65),11,GRAY)
        text(12.2,7.12,.7,.3,f'{n:02d} / 12',10,GRAY)
        page.notes_slide.notes_text_frame.text=f"目安 {s['seconds']}秒\n\n{s['notes']}\n\n注記：{s['foot']}"
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        for artist in ax.texts:
            bounds=artist.get_window_extent(renderer)
            assert bounds.x0>=0 and bounds.x1<=fig.bbox.width+1, (n,artist.get_text(),'horizontal overflow')
        pdf.savefig(fig)
        fig.savefig(PRE/f'{n:02d}.png',dpi=110)
        plt.close(fig)
prs.save(OUT/'研究進捗発表_10月19日-23日.pptx')

sources={
 '被験者比較・融合・測定': ROOT/'20261022/evidence_based_improvement/根拠に基づく音声統合_追加8名検証報告.md',
 '語彙処理の修正':ROOT/'20261022/vocabulary_stability_repair/専門語彙DB_検証改善報告.md',
 '設問別仮ラベル':ROOT/'20261023/oral_answer_paper_proxy/検証報告.md',
 '回答内容採点と照合':ROOT/'20261023/oral_answer_content_audit/回答内容採点と仮ラベル検証.md'}
md=['# 発表構成・台本（12枚、8～10分）','',f"設定時間合計：{sum(x['seconds'] for x in S)}秒（{sum(x['seconds'] for x in S)/60:.1f}分）。読み上げ速度や図の説明で調整してください。",'',
    '対象は10/19～10/23。スライドのノートにも同じ台本を収録しています。',
    '今回の旧20名75%は専門語彙処理V1・固定C=0.1の比較です。以前の条件探索時の75%と同じ結果として扱わないでください。過去の80%も語彙処理が異なる探索値です。','']
for i,s in enumerate(S,1):
    md += [f"## {i}. {s['title']}（{s['seconds']}秒）",'', 'スライドに示す内容：','']+[f'- {x}' for x in s['lines']]+['',f"伝えること：{s['message']}",'','発表原稿：','',s['notes'],'']
    if s['fig']: md += [f"使用図：[ {s['fig']} ](figures/{s['fig']}.png)",'']
    if s['foot']: md += [f"補足：{s['foot']}",'']
md += ['## 想定質問と回答','',
 '**音声は使わない方がよいという結論ですか？**\n今回の特徴・統合方法では追加8名で改善しなかったという結果です。音声全般が無効とは言えません。測定誤差、集団差、学習目標のずれを切り分ける必要があります。','',
 '**以前の80%と矛盾しませんか？**\n80%は旧20名での条件探索を経た候補値です。今回のV1修正後は旧20名75%、追加8名50%でした。評価集団と語彙処理が異なるため、同じ条件の結果として並べません。','',
 '**8名は未知データですか？**\n旧20名と別の参加者で、この比較のモデル学習・条件選択には入れていません。ただし研究全体では結果を確認して処理を検討済みなので、完全に未使用の独立最終テストではありません。','',
 '**精度低下は統計的に確かですか？**\n被験者単位の改善0名・悪化2名に対する対応のある正確検定はp=0.50でした。低下を観測しましたが、8名で一般的な悪影響を確定することはできません。','',
 '**54.3%はモデルの精度ですか？**\n違います。ペーパーテストから作った仮ラベルと口頭回答のAI暫定採点が一致した割合です。モデル予測の正解率ではありません。','',
 '**AI採点は正解として信頼できますか？**\n現時点では暫定です。要確認57回答を人が点検し、可能なら複数採点者の一致も確認します。別の採点案では手法の優劣も変わったため、確定正解として扱いません。','',
 '**被験者では正解なのに回答では不正解になるのはなぜですか？**\n被験者評価は総得点ラベルとの一致、回答評価は説明内容との一致です。一人の中でも回答内容の良し悪しは異なり、6回答の確率をまとめると一部の誤りが目立たなくなることもあります。','',
 '**次に再学習するなら何を変えますか？**\nまず推定対象と採点基準、音声測定を固定します。被験者を推定する場合は回答集約を、回答内容を推定する場合は回答別ラベルによる学習を検討します。新規評価者を特徴選択・補正・条件選択に混ぜない手順で比較します。','',
 '## 図表・数値の出典','']+[f'- {name}：[報告書]({path})' for name,path in sources.items()]
(OUT/'発表構成と台本.md').write_text('\n'.join(md),encoding='utf-8')
table=metrics[metrics.method.isin(['text','audio','early'])].copy()
table.to_csv(OUT/'被験者比較_根拠データ.csv',index=False,encoding='utf-8-sig')
rows.to_csv(OUT/'回答比較_根拠データ.csv',encoding='utf-8-sig')
agreement.to_csv(OUT/'ラベル一致_根拠データ.csv',index=False,encoding='utf-8-sig')
(OUT/'README.md').write_text('''# 10/19～10/23 研究進捗発表

- `研究進捗発表_10月19日-23日.pptx`：12枚。本文は編集可能。発表原稿をノートに収録。
- `研究進捗発表_10月19日-23日.pdf`：配布・閲覧用。同じデータとレイアウト指定から描画。
- `発表構成と台本.md`：構成、約9.9分の原稿、想定質問、出典。
- `figures/`：4図を300dpi PNGとベクターPDFで収録。
- `preview/`：全スライドのプレビュー。PowerPointの実機描画ではありません。
- `*_根拠データ.csv`：図表に対応する保存済み集計。

再生成：プロジェクト直下で `./rakuten-env/bin/python 20261023/progress_presentation/build_presentation.py`

依存：python-pptx、matplotlib、pandas、numpy、Noto Sans CJK JP。
PowerPointでフォントがない場合は游ゴシック等へ置き換えて最終表示を確認してください。
この作業では既存の分析結果を可視化しました。再学習・採点変更・DB接続はしていません。
追加8名は後から集めた群ですが完全未使用の最終テストではありません。内容採点はAI暫定評価です。
被験者単位と回答単位の結果は正解基準・分母が異なり、同一指標の改善比較として扱いません。
''',encoding='utf-8')
print(json.dumps({'slides':len(S),'seconds':sum(s['seconds'] for s in S),'output':str(OUT)},ensure_ascii=False))
