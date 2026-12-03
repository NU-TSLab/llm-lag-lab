"""Create slide-ready, anonymous figures for the new-question pilot."""
import argparse
from pathlib import Path

from evaluate_audio_transfer import HERE, CORE, Data, aggregate, classify, np, pd
from make_weekly_progress_figures import plt, PdfPages, line, rect, INK, MUTED, BLUE, TEAL, RED, LINE, LIGHT, TEAL_BG, RED_BG, WHITE
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

BLUE_BG = '#E8F1FB'
AMBER_BG = '#FFF3DE'
AMBER = '#805413'
PEOPLE = ['N01', 'N02']
FEATURES = [('run_mean', '平均連続発話時間', '秒'), ('ratio', '内部発話割合', '%')]


def page(stage, title, sub):
    f = plt.figure(figsize=(13.33, 7.5), facecolor=WHITE)
    line(f, .05, .94, f'新版テストの予備検証   |   {stage}', 12, TEAL, 'bold')
    line(f, .05, .867, title, 24, INK, 'bold')
    line(f, .05, .795, sub, 13, MUTED)
    return f


def footer(f, conclusion, note, highlight=TEAL):
    rect(f, .05, .095, .90, .10, TEAL_BG if highlight == TEAL else AMBER_BG,
         TEAL_BG if highlight == TEAL else AMBER_BG)
    line(f, .068, .145, conclusion, 14.7, highlight, 'bold')
    line(f, .05, .049, note, 9.7, MUTED)


def flow():
    f = page('01 目的・手法', '「設問の対応」と「モデルの判定」を分けて確認',
             '従来の誤分類は、筆記と口頭の問いのずれなのか、それともモデルの判定の問題なのか。')
    for yy, num, color, xtexts in [
        (.49, '① 設問の対応', BLUE, [('新版の筆記25問', '2名の正誤を6テーマに対応づける'),
           ('口頭の点数を予測', '筆記の到達段階を口頭0〜3点に換算'), ('口頭回答を暫定採点', '予測と照合し、ずれた設問を探す')]),
        (.24, '② モデルの判定', TEAL, [('従来の28名で学習', '多クラスロジスティック回帰'),
           ('新規2名の各回答を推定', 'テキストのみ／音声のみ／統合型'), ('6回答を加重平均', '音声補正・特徴追加・重みを切り分ける')]),
    ]:
        line(f, .05, yy+.20, num, 14.5, color, 'bold')
        for j, (title, sub) in enumerate(xtexts):
            x = .05+j*.307
            if j: line(f, x-.0105, yy+.079, '→', 18, color, 'bold', ha='center')
            rect(f, x, yy, .286, .156, LIGHT, LINE)
            line(f, x+.016, yy+.105, title, 15, INK, 'bold')
            line(f, x+.016, yy+.052, sub, 10.8, MUTED)
    footer(f, '筆記と口頭が同じ内容を測れているかを確認してから、推定結果を解釈する。',
           '新版の低・中・高の正解基準は未確定。モデルの推定には新規2名の筆記点を用いていない。')
    return f


def alignment(data):
    count = int(data.gap.eq(0).sum()); assert (count, len(data)) == (5, 12)
    f = page('02 筆記と口頭', f'筆記の予測と口頭の暫定採点が一致したのは {count}/{len(data)}件',
             '口頭の各テーマで比較。表の「1 → 3」は、筆記から1点と予測し、口頭では暫定3点だったことを示す。')
    cols = [(.05,.297),(.358,.280),(.649,.301)]
    for (x,w), title in zip(cols, ['口頭のテーマ', 'A（筆記64点）', 'B（筆記72点）']):
        rect(f,x,.665,w,.069,BLUE,BLUE,.008); line(f,x+w/2,.7,title,13,WHITE,'bold',ha='center')
    for i, q in enumerate(data.oral.unique()):
        y=.617-i*.061
        grp=data.loc[data.oral.eq(q)].set_index('participant')
        x,w=cols[0]; rect(f,x,y-.025,w,.050,LIGHT,LINE,.006)
        line(f,x+.017,y,f'{q}　{grp.iloc[0].theme}',12.8,INK,'bold')
        for pid,(x,w) in zip(PEOPLE,cols[1:]):
            r=grp.loc[pid]; mismatch=r.gap!=0
            rect(f,x,y-.025,w,.050,RED_BG if mismatch else TEAL_BG,WHITE,.006)
            line(f,x+w/2,y,f'{int(r.predicted_oral_level)}  →  {int(r.pilot_oral_level)}',14,
                 RED if mismatch else TEAL,'bold',ha='center')
    footer(f,'O4は両名とも0 → 2点。筆記で材料名は誤答したが、口頭では発電の仕組みを一部説明。',
           '赤＝不一致。予測は対応表の段階ルール、口頭は自動文字起こしに基づく単独の暫定採点。2名×6回答。')
    return f


def acoustic(summary, normal):
    f = page('03 音声特徴', '補正前はBの方が高いが、本人の普段と比べると逆転',
             'A＝筆記64点、B＝筆記72点。各人の回答6件の平均を、同じ人の通常会話と比較。')
    for j,(key, title, unit) in enumerate(FEATURES):
        x = .05+j*.462
        line(f,x,.709,title,17,INK,'bold')
        l=.427
        ax=f.add_axes([x+.057,.365,.337,.29]); ax.spines[['top','left','right','bottom']].set_visible(False)
        scale=100 if unit=='%' else 1
        rr=summary.loc[key]
        line(f,x,.670,f'過去28名の筆記得点との順位相関：{rr.old28_rho:+.3f}',9.8,MUTED)
        points=[(rr.new_N01_mean,normal.loc['N01',key]),(rr.new_N02_mean,normal.loc['N02',key])]
        maxx=83 if unit=='%' else 1.36
        ax.set_xlim(0,maxx); ax.set_ylim(-.42,1.43); ax.set_xticks(np.arange(0,81,20) if unit=='%' else np.arange(0,1.26,.25))
        ax.tick_params(axis='both',length=0,labelsize=9.5,labelcolor=MUTED,pad=6);ax.grid(axis='x',zorder=0,color=LINE)
        ax.set_yticks([0,1],['B','A']);ax.set_axisbelow(True)
        for (ans,base), yy,col in zip(points,[1,0],[BLUE,TEAL]):
            a,b=ans*scale,base*scale
            style=(lambda q:f'{q:.1f}%') if unit=='%' else (lambda q:f'{q:.3f}秒')
            ax.plot([a,b],[yy,yy],lw=2,color=col,zorder=3)
            ax.scatter([b],[yy],s=103,facecolors=WHITE,edgecolors=col,linewidth=1.65,zorder=4)
            ax.scatter([a],[yy],s=38,color=col,zorder=5)
            ax.annotate(style(a),(a,yy),(0,10),textcoords='offset points',ha='center',va='bottom',color=col,fontsize=10,weight='bold')
            ax.annotate(style(b),(b,yy),(0,-12),textcoords='offset points',ha='center',va='top',color=MUTED,fontsize=9.5)
        line(f,x+.064,.315,f'● 回答6件の平均    ○ 通常会話',10.2,MUTED)
        corrected=summary.loc['relative_'+key]
        rect(f,x,.219,l,.065,LIGHT,LINE,.008)
        line(f,x+.014,.252,f'補正後   A {corrected.new_N01_mean:+.3f}  ＞  B {corrected.new_N02_mean:+.3f}',13,INK,'bold')
    footer(f,'Bの回答はAよりよく続くが、B自身の通常会話と比べると、両特徴とも低い。',
           '補正後は (回答−通常会話) ÷ (|通常会話|＋安定化項) の6回答平均。補正値には秒・%の単位はない。')
    return f


def build_predictions(features, text, past_results):
    d=Data(); y=d.coarse[d.who]; ix=np.arange(len(d.x)); assert len(d.ids)==28
    normals=features.loc[features.question_id.eq('normal')].set_index('pilot_id')
    new=features.loc[features.question_id.ne('normal')].sort_values(['pilot_id','question_id']).reset_index(drop=True)
    assert new[['pilot_id','question_id']].equals(text[['pilot_id','question_id']])
    nt=text[['sentence_score','vocabulary_score']].to_numpy(); ot=d.g['text']; raw=new[CORE].to_numpy()
    base=normals.loc[new.pilot_id,CORE].to_numpy(); floor=np.maximum(.1*np.median(abs(d.reference),axis=0),.001)
    results={}; details={}
    for correction,new_a,old_a in [('補正なし',raw,d.raw),('基準音声で補正',(raw-base)/(abs(base)+floor),(d.raw-d.reference)/(abs(d.reference)+floor))]:
        for dim in (2,3):
            for mode in ('音声のみ','統合型'):
                oo,nn=old_a[:,-dim:],new_a[:,-dim:]
                if mode=='統合型': oo,nn=np.c_[ot,oo],np.c_[nt,nn]
                pre=make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(oo)
                prob=classify(pre.transform(oo),ix,y,pre.transform(nn))
                for pid, group in new.groupby('pilot_id').indices.items():
                    answer=prob[group]; pred,w=aggregate(answer)
                    results[(correction,dim,mode,pid)]=pred['prediction']
                    if correction=='補正なし':details[(dim,mode,pid)]=(answer,w)
                    if correction=='基準音声で補正':
                        method=mode if dim==2 else f'感度分析_{mode}従来3特徴'
                        match=past_results.loc[(pid,method)]
                        assert np.allclose([pred['p_low'],pred['p_middle'],pred['p_high']],match[['p_low','p_middle','p_high']].to_numpy(float),atol=1e-10,rtol=0)
    return results,details


def table(results, text):
    f=page('04 推定結果', '同じ2名でも、音声の入力条件で判定が変わった',
           '従来の28名で学習し、新規2名に推定。Aを「中」、Bを「高」と仮定した場合の比較。')
    xs=[.05,.334,.49,.644,.80,.95]
    for j,label in enumerate(['音声の条件','A｜音声のみ','B｜音声のみ','A｜統合型','B｜統合型']):
        x,w=xs[j],xs[j+1]-xs[j]-.004
        rect(f,x,.657,w,.076,BLUE,BLUE,.007);line(f,x+w/2,.695,label,12.8,WHITE,'bold',ha='center')
    for i,(correction,dim) in enumerate([('補正なし',2),('基準音声で補正',2),('補正なし',3),('基準音声で補正',3)]):
        y=.607-i*.078
        for j in range(5):
            x,w=xs[j],xs[j+1]-xs[j]-.004
            pid=PEOPLE[(j-1)%2]
            pred=results.get((correction,dim,'音声のみ' if j<3 else '統合型',pid)) if j else None
            good=pred==('中' if pid=='N01' else '高')
            bg=LIGHT if j==0 else TEAL_BG if good else RED_BG
            rect(f,x,y-.029,w,.058,bg,WHITE,.007)
            line(f,x+(.014 if j==0 else w/2),y,f'{dim}特徴・{correction}' if j==0 else pred,12.7 if j==0 else 15.5,
                 INK if j==0 else TEAL if good else RED,'bold',ha='left' if j==0 else 'center')
    preds=[text.loc[(pid,'テキストのみ'),'prediction'] for pid in PEOPLE]
    line(f,.052,.287,f'テキストのみ：A「{preds[0]}」／B「{preds[1]}」',13,INK,'bold')
    line(f,.052,.237,'2特徴＝平均連続発話時間＋内部発話割合。3特徴＝左記2つ＋発声待ち時間。',11.2,MUTED)
    footer(f,'補正なしの2特徴では、音声のみ・統合型ともに A「中」／B「高」。',
           '緑＝仮ラベルと一致、赤＝不一致。新版の正解ラベルは未確定で、精度の検証結果ではない。')
    return f


def weight_test(details):
    f=page('05 判定が変わった理由', 'Aが「低」に動いたのは、特徴の追加か、重み付けか',
           '基準音声補正なしで、3特徴の回答別予測は固定。6回答のまとめ方だけを変えた。')
    for j,(kind,msg) in enumerate([('音声のみ','重みをそろえると「中」に戻った'),('統合型','重みをそろえても「低」のまま')]):
        x=.05+j*.465
        pred,w=details[(3,kind,'N01')]
        pp=[w@pred,pred.mean(0)]
        names=['低','中','高']; labels=[names[int(v.argmax())] for v in pp]
        rect(f,x,.315,.435,.402,LIGHT,LINE)
        line(f,x+.02,.67,kind,17,INK,'bold')
        for k,(label,v,method) in enumerate(zip(labels,pp,['確信度で加重平均','6問を均等に平均'])):
            rr=x+.105+k*.223
            line(f,rr,.583,method,11.5,MUTED,ha='center')
            line(f,rr,.507,label,28,RED if label=='低' else TEAL,'bold',ha='center')
            line(f,rr,.449,f'低 {v[0]:.2%} ／ 中 {v[1]:.2%}',9.5,MUTED,ha='center')
        line(f,x+.217,.506,'→',19,MUTED,'bold',ha='center')
        line(f,x+.217,.366,msg,14.8,INK,'bold',ha='center')
    _,w2=details[(2,'統合型','N01')];_,w3=details[(3,'統合型','N01')]
    line(f,.053,.255,f'例：統合型のq2はどちらも「低」だったが、集約での重みが {w2[1]:.1%} → {w3[1]:.1%} に増加。',12,MUTED)
    footer(f,'音声のみ：重み付けで逆転。   統合型：回答別の予測も低寄りで、重み付けがさらに増幅。',
           '表示の確率は6回答の集約値。被験者Aの仮ラベルは「中」。この例だけで一般的な優劣は決められない。')
    return f


def main(out, refresh=False):
    if out.exists() and not refresh: raise FileExistsError(out)
    oral=pd.read_csv(HERE/'paper_oral_evaluation/口頭6問_筆記の予測と暫定採点.csv')
    af=pd.read_csv(HERE/'features/音声特徴_全14録音.csv'); normal=af.loc[af.question_id.eq('normal')].set_index('pilot_id')
    summary=pd.read_csv(HERE/'results/旧28名と新規2名の特徴比較.csv').set_index('feature')
    t=pd.read_csv(HERE/'three_input_transfer/12回答_テキスト特徴.csv')
    past=pd.read_csv(HERE/'three_input_transfer/被験者単位_三方式の予測.csv').set_index(['pilot_id','method'])
    result,detail=build_predictions(af,t,past)
    stems=['図1_検証の流れ','表1_筆記と口頭の対応','図2_基準音声補正で傾向が逆転','表2_入力条件別の推定結果','図3_重み付けの影響']
    pages=[flow(),alignment(oral),acoustic(summary,normal),table(result,past),weight_test(detail)]
    out.mkdir(parents=True,exist_ok=refresh)
    with PdfPages(out/'新規2名_進捗発表図表.pdf') as pdf:
        for stem,fig in zip(stems,pages):
            fig.savefig(out/f'{stem}.png',dpi=180,facecolor=WHITE)
            pdf.savefig(fig,facecolor=WHITE)
            plt.close(fig)
            print(stem,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=HERE/'progress_figures')
    parser.add_argument('--refresh',action='store_true',help='Overwrite the six generated files, leaving all other files alone')
    args=parser.parse_args();main(args.out,args.refresh)
