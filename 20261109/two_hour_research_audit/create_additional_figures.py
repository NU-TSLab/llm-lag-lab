from common import *
os.environ['MPLCONFIGDIR']=str(OUT/'runtime_cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import spearmanr
font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})

def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(new_path(f'figures/{name}.{ext}'),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def main():
    alignment=pd.read_csv(OUT/'target_alignment/participant_target_profiles.csv');z=alignment[alignment.profile=='primary'];fig,axes=plt.subplots(1,3,figsize=(12,4.5))
    for ax,cohort,title in zip(axes[:2],['old20','new8'],['旧20名：総合得点と口頭回答','追加8名：総合得点と口頭回答']):
        part=z[z.cohort==cohort];rho=spearmanr(part.paper_score,part.content_mean).statistic
        ax.scatter(part.paper_score,part.content_mean,s=55,color='#2563eb' if cohort=='old20' else '#d97706',alpha=.85)
        ax.set(xlabel='ペーパーテスト総合得点（100点満点）',ylabel='6回答の平均内容点（0〜2）',ylim=(-.1,2.1),xlim=(0,100),title=f'{title}\nSpearman ρ={rho:.3f}, n={len(part)}')
        if cohort=='new8':
            for (score,value),group in part.groupby(['paper_score','content_mean']):
                ax.annotate(','.join(group.participant_id),(score,value),xytext=(3,5),textcoords='offset points',fontsize=8)
    part=z[z.cohort=='new8'];rho=spearmanr(part.paper_direct_equal_question,part.content_mean_direct).statistic
    axes[2].scatter(part.paper_direct_equal_question*100,part.content_mean_direct,s=55,color='#059669')
    axes[2].set(xlabel='対応する筆記設問の正答率（設問別平均、%）',ylabel='対応5口頭回答の平均内容点（0〜2）',ylim=(-.1,2.1),xlim=(-5,105),title=f'追加8名：直接対応する設問へ限定\nSpearman ρ={rho:.3f}, n=8')
    fig.suptitle('図7　筆記の総合得点と口頭で説明できる内容の食い違い',fontsize=14)
    fig.text(.5,.005,'内容点はAI暫定採点。対応表ではq3に直接対応する筆記問題がないため右図から除外。群の品質・因果を確定する比較ではない。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.045,1,.93));save(fig,'図7_筆記得点と口頭回答の対応')
    # Fixed original participant target, exactly reproduced.
    metrics=pd.read_csv(OUT/'participant/metrics.csv');fig,axes=plt.subplots(2,3,figsize=(11,7.7))
    for row,(scope,prefix) in enumerate([('all28_LOPO','28名LOPO'),('old20_to_new8','旧20名学習→追加8名')]):
        for col,(family,label) in enumerate([('text','テキストのみ'),('audio','音声のみ'),('fusion','テキスト＋音声')]):
            rec=metrics[(metrics.scope==scope)&(metrics.stage=='fixed')&(metrics.family==family)].iloc[0];cm=np.array(json.loads(rec.cm));ax=axes[row,col]
            ax.imshow(cm,cmap='Blues',vmin=0,vmax=12 if row==0 else 5)
            for i in range(3):
                for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=18,color='white' if cm[i,j]>(6 if row==0 else 2.5) else 'black')
            ax.set(xticks=range(3),xticklabels=LABELS,yticks=range(3),yticklabels=LABELS,xlabel='予測',ylabel='正解',title=f'{label}\n{prefix}：{rec.correct}/{rec.n}名（{rec.accuracy*100:.1f}%）')
    fig.suptitle('図8　被験者得点ラベル：全体LOPOの高精度は追加群への改善と同義ではない',fontsize=14)
    fig.text(.5,.005,'固定LR C=.1・L2・balanced。各回答の確率を求め、6回答を確信度加重平均。追加8名の正解は低5・中3・高0。',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.035,1,.94));save(fig,'図8_被験者単位_混同行列比較')
    reg=pd.read_csv(OUT/'score_regression/metrics.csv');families=['training_mean','text','audio','fusion','audio_activity'];names=['学習側平均','テキスト2値','音声3特徴','テキスト＋音声','音声＋活動量'];colors=['#9ca3af','#2563eb','#d97706','#059669','#9333ea']
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6),sharex=True)
    for ax,scope,title in zip(axes,['all28_LOPO','old20_to_new8'],['28名LOPO','旧20名→追加8名']):
        z=reg[(reg.scope==scope)&(reg.stage=='nested')].set_index('family').loc[families];values=z.mae_points.to_numpy();ax.barh(range(5),values,color=colors)
        for j,value in enumerate(values):ax.text(value+.15,j,f'{value:.2f}点',va='center')
        ax.set(yticks=range(5),yticklabels=names,xlim=(0,19),xlabel='得点予測の平均絶対誤差（小さいほど良い）',title=title);ax.invert_yaxis()
    fig.suptitle('図9　三分類をやめて得点を直接予測しても、統合の改善は群で変わる',fontsize=14)
    fig.text(.5,.005,'正式採点「★考慮無し」の100点満点得点。6回答特徴の平均→Ridge回帰。αは学習側LOPOのMAEで選択。',ha='center',fontsize=10);fig.tight_layout(rect=(0,.05,1,.94));save(fig,'図9_連続得点_Ridge回帰の対照')
    # Reuse the previously completed listening audit, explicitly labelled as existing evidence.
    human=pd.read_csv(ROOT/'20261109/fixed_vad_classification_comparison/human_audit_metrics.csv');h=human[(human.selection=='random_stratum_weighted_complete24')&(human.boundary_scope=='all_frames')].set_index('condition')
    previous=pd.read_csv(ROOT/'20261109/fixed_vad_classification_comparison/classification_metrics.csv');pv=previous[(previous.evaluation=='all28_LOPO')&(previous['mode']=='fusion')].set_index('condition')
    # Use verified fixed results; exact condition names checked rather than row order.
    assert abs(pv.loc['energy_current','accuracy']-23/28)<1e-10
    q=pd.read_csv(OUT/'main/metrics.csv');rv=pd.read_csv(OUT/'detector/metrics.csv')
    qenergy=q[(q.scope=='all28_LOPO')&(q.stage=='fixed')&(q.family=='question_fusion')].accuracy.iloc[0]
    qrv=rv[(rv.scope=='all28_LOPO')&(rv.stage=='fixed')&(rv.family=='question_fusion_rvad')].accuracy.iloc[0]
    fig,axes=plt.subplots(1,3,figsize=(11,4.6))
    settings=[([h.loc['energy_current','f1'],h.loc['rvad_native','f1']],'既存の聴取監査：発話検出F1\n無作為24区間・層別重み付き'),([pv.loc['energy_current','accuracy'],pv.loc['rvad_native','accuracy']],'被験者得点ラベル：Accuracy\n既存28名LOPOの再掲'),([qenergy,qrv],'回答内容ラベル：Accuracy\n今回168回答・質問IDあり')]
    for ax,(values,title) in zip(axes,settings):
        ax.bar([0,1],values,color=['#2563eb','#d97706']);ax.set(xticks=[0,1],xticklabels=['現行Energy','rVADfast'],ylim=(0,1.08),title=title)
        for j,value in enumerate(values):ax.text(j,value+.02,f'{value:.3f}',ha='center')
    fig.suptitle('図10　発話の測定精度と、異なる正解基準での分類精度は別に評価する',fontsize=14)
    fig.text(.5,.005,'音声分類は同じLR設定で各VADの特徴から学習し直した結果。左・中央は既存監査の再掲。指標と対象が異なるため値を直接比較しない。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.93));save(fig,'図10_測定精度と分類目的の違い')
    print('Four additional figure sets created',flush=True)
if __name__=='__main__':main()
