"""追加発表図表。保存済み集計から描画し、再学習や採点変更はしない。"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'additional_figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Noto Sans CJK JP','pdf.fonttype':42})
NAVY='#16324F'; TEAL='#128C88'; GRAY='#586879'

def table_image(name,title,columns,rows,notes,widths,colors=None):
    fig,ax=plt.subplots(figsize=(13,6.5))
    fig.patch.set_facecolor('white'); ax.axis('off')
    fig.text(.05,.92,title,fontsize=24,weight='bold',color=NAVY)
    tbl=ax.table(cellText=rows,colLabels=columns,cellLoc='center',colWidths=widths,bbox=[0,.32,1,.48])
    tbl.auto_set_font_size(False); tbl.set_fontsize(18)
    for (i,j),cell in tbl.get_celld().items():
        cell.set_edgecolor('white'); cell.set_linewidth(2)
        if i==0:
            cell.set_facecolor(NAVY); cell.get_text().set_color('white'); cell.get_text().set_weight('bold')
        else:
            cell.set_facecolor('#EFF4F8' if i%2 else '#F8FAFC'); cell.get_text().set_color(NAVY)
            if colors and (i,j) in colors: cell.set_facecolor(colors[(i,j)])
    for i,line in enumerate(notes): fig.text(.05,.24-i*.047,line,fontsize=12.5,color=GRAY)
    fig.subplots_adjust(left=.05,right=.95,top=.88,bottom=.12)
    fig.savefig(OUT/f'{name}.png',dpi=300,facecolor='white')
    fig.savefig(OUT/f'{name}.pdf',facecolor='white')
    plt.close(fig)

c=pd.read_csv(ROOT/'20261022/score_audio_correlations/correlation_tests.csv')
features=[('response_onset_latency_seconds','発声待ち時間'),('internal_speech_ratio','内部発話割合'),('continuous_speech_mean_seconds','平均連続発話時間')]
for rep,name,title in [('元の特徴値','追加図1_相関比較_補正前','音声特徴とテスト得点の相関（補正前）'),('基準音声相対差','追加図2_相関比較_基準音声補正後','音声特徴とテスト得点の相関（基準音声補正後）')]:
    rows=[]; selected=[]
    for key,label in features:
        vals=[]
        for cohort in ['旧20名','新8名']:
            r=c[(c.representation==rep)&(c.feature==key)&(c.cohort==cohort)].iloc[0]
            vals.append(f'{r.spearman_rho:+.3f}'+(' *' if r.bh_q_18tests<.05 else ''))
            selected.append(r)
        rows.append([label]+vals)
    table_image(name,title,['音声特徴','旧20名（n=20）','追加8名（n=8）'],rows,[
        '各被験者の6回答を平均し、ペーパーテスト実得点とのSpearman順位相関係数を算出。',
        '*：18検定の多重比較補正後 q < 0.05。旧20名は特徴選択に使用済みの探索データ。',
        '追加8名は少数で得点範囲も狭い。群間の相関差の有意性を示す表ではない。',
        '発声待ち時間＝録音開始から最初のVAD活動まで。質問終了からの時間ではない。'],[.44,.28,.28])
    pd.DataFrame(selected).to_csv(OUT/f'{name}_出典値.csv',index=False,encoding='utf-8-sig')

a=pd.read_csv(ROOT/'20261023/oral_answer_content_audit/model_predictions_vs_content.csv')
p=pd.read_csv(ROOT/'20261022/evidence_based_improvement/participant_predictions.csv')
ev='old20_train_new8_test'; pid='P008'
a=a[(a.training_target=='participant_total')&(a.evaluation==ev)&(a.participant_id==pid)]
p=p[(p.evaluation==ev)&(p.participant_id==pid)]
text=a[a.model=='text'].sort_values('question_id')
fusion=a[a.model=='text_audio'].sort_values('question_id')
assert len(text)==len(fusion)==6
assert text.content_label.tolist()==fusion.content_label.tolist()
truth=text.content_label.tolist()
rows=[['内容の暫定採点']+[f'{r.content_label}'+(' ※' if r.review else '') for r in text.itertuples()]]
colors={}
for i,(label,frame) in enumerate([('テキストの予測',text),('統合の予測',fusion)],2):
    rows.append([label]+frame.predicted.tolist())
    for j,(t,pred) in enumerate(zip(truth,frame.predicted),1): colors[(i,j)]='#DDF1EA' if t==pred else '#FBE6DD'
tp=p[p.method=='text'].iloc[0]; fp=p[p.method=='early'].iloc[0]
assert tp.true_label==fp.true_label=='低' and tp.predicted==fp.predicted=='低'
tc=int((text.predicted==text.content_label).sum()); fc=int((fusion.predicted==fusion.content_label).sum())
table_image('追加図3_6回答と被験者判定','6回答の内容と、被験者単位の判定の違い（例：P008）',
    ['比較項目']+[f'q{i}' for i in range(1,7)],rows,[
        f'被験者の正解＝低 ／ テキスト最終判定＝低 ／ 統合最終判定＝低：両方式とも被験者単位では正解。',
        f'回答内容との一致：テキスト {tc}/6回答、統合 {fc}/6回答。緑＝暫定採点と一致、薄橙＝不一致。',
        '※：人による確認が必要な採点。全体もAI暫定採点であり、確定正解ではない。',
        '旧20名で学習→追加8名のうち1名。集約後は正解でも回答内容との不一致が残る例として選定。'],[.28]+[.12]*6,colors)
a[a.model.isin(['text','text_audio'])].to_csv(OUT/'追加図3_回答別出典値.csv',index=False,encoding='utf-8-sig')
p[p.method.isin(['text','early'])].to_csv(OUT/'追加図3_被験者別出典値.csv',index=False,encoding='utf-8-sig')

v=pd.read_csv(ROOT/'20261022/vocabulary_stability_repair/evaluation_metrics.csv')
rows=[]; selected=[]
for mode,label in [('text','テキストのみ'),('text_audio','テキスト＋音声')]:
    counts=[]; cells=[]
    for variant in ['historical','stable_v1']:
        r=v[(v.evaluation==ev)&(v.variant==variant)&(v['mode']==mode)].iloc[0]
        counts.append(int(r.correct)); cells.append(f'{int(r.correct)}/8名（{100*r.accuracy:.1f}%）'); selected.append(r)
    rows.append([label]+cells+[f'{counts[1]-counts[0]:+d}名'])
table_image('追加図4_語彙処理の修正前後','専門語彙スコアの採用規則を固定した結果',['方式','過去保存値','再現性修正版V1','正解人数の変化'],rows,[
    '旧20名で学習→追加8名を評価。正解は被験者単位のペーパーテスト総得点ラベル。',
    'V1は語彙スコアを再計算して再学習。分類器・音声特徴・集約方法の仕様は固定。',
    '修正後、168回答×3回の計算で語彙スコア差0。テキストは1名改善、統合は変化なし。',
    '再現性の修正が目的。DB全体の妥当性や、未知データでの改善を保証する結果ではない。'],[.23,.29,.29,.19])
pd.DataFrame(selected).to_csv(OUT/'追加図4_出典値.csv',index=False,encoding='utf-8-sig')
(OUT/'図表の説明.md').write_text('''# 追加発表図表

各図は300dpi PNGとベクターPDF。既存CSVから再作図し、モデル学習・採点変更は行っていない。

- 追加図1：補正前の3特徴の相関。先の説明に挙げた数値はこちら。
- 追加図2：基準音声に対する相対差へ変換した後の相関。モデルの話者補正に対応する補足。
- 追加図3：追加群P008の実例。被験者単位では両モデルが正解だが、内容採点への一致はテキスト2/6、統合2/6。説明のため選定した例であり、典型性・全体頻度を示さない。
- 追加図4：専門語彙処理V1の修正前後。元DBの全問題を解決したという意味ではない。

図1・2の相関は、補正前／相対差変換後の各回答特徴を被験者ごとに算術平均した値と実得点の関係。予測確率の加重平均とは異なる。

出典：20261022/score_audio_correlations/correlation_tests.csv、20261022/vocabulary_stability_repair/evaluation_metrics.csv、20261022/evidence_based_improvement/participant_predictions.csv、20261023/oral_answer_content_audit/model_predictions_vs_content.csv。

音声波形のイベント図は今回作成していない。確定したイベント区間を音声と照合してから別途作成する必要がある。

再生成：./rakuten-env/bin/python 20261023/progress_presentation/build_extra_figures.py
''',encoding='utf-8')
print(OUT)
