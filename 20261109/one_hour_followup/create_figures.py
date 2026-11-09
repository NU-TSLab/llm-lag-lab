from study import *
os.environ['MPLCONFIGDIR']=str(OUT/'runtime_cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})

def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(new_path(f'figures/{name}.{ext}'),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def main():
    trace=pd.read_csv(OUT/'trace/stage_metrics.csv');labels=['① 回答学習→確率の確信度加重平均','② 同じモデル→確率を均等平均','③ 同じモデル→線形スコアを均等平均','④ 人平均で学習・回答側の尺度化を維持','⑤ 人平均で学習・人平均側で尺度化'];stages=list(trace.stage.unique())
    # The trace source was written in the explicitly controlled stage order.
    expected=['A_confidence_probability','B_uniform_probability','C_uniform_linear_score','D_train_person_mean_answer_scale','E_train_person_mean_person_scale'];assert stages==expected
    columns=['旧20名LOPO','28名LOPO','旧20名→追加8名'];scopes=['old20_LOPO','all28_LOPO','old20_to_new8'];cells=[]
    for stage in stages:
        row=[]
        for scope in scopes:
            r=trace[(trace.stage==stage)&(trace.scope==scope)].iloc[0];row.append(f'{r.correct}/{r.n}名（{100*r.accuracy:.1f}%）')
        cells.append(row)
    fig,ax=plt.subplots(figsize=(12.5,4.2));ax.axis('off');table=ax.table(cellText=cells,rowLabels=labels,colLabels=columns,cellLoc='center',loc='center',colWidths=[.2,.2,.25]);table.auto_set_font_size(False);table.set_fontsize(11);table.scale(1,2.0)
    ax.set_title('図1　同じ5特徴・同じLRで、変更箇所を分離した比較',pad=16)
    fig.text(.5,.01,'全段階C=.1・balanced。人平均の学習は重み6で損失の尺度をそろえる。⑤の6/8名は従来テキスト単独と同数。',ha='center',fontsize=10);save(fig,'図1_推定単位と尺度化_段階比較')
    case=pd.read_csv(OUT/'cases/answer_weights.csv');z=case[case.participant_id=='P012'];decision=pd.read_csv(OUT/'cases/decisions.csv');zz=decision[decision.participant_id=='P012']
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5));x=np.arange(6)
    for j,(name,label,color) in enumerate([('confidence_weight','従来の確信度重み','#d97706'),('capped_weight','上限25%','#2563eb'),('uniform_weight','均等重み','#059669')]):axes[0].bar(x+(j-1)*.23,z[name],width=.23,label=label,color=color)
    axes[0].set(xticks=x,xticklabels=z.question_id,ylim=(0,.65),ylabel='最終判定への重み',title='P012：q2だけで55.6%を占めた');axes[0].legend(fontsize=9)
    rules=['confidence','cap025','uniform','mean_logits'];pred=[zz[zz.rule==r].predicted.iloc[0] for r in rules];values=[zz[zz.rule==r].truth_probability.iloc[0] for r in rules]
    axes[1].bar(range(4),values,color=['#d97706','#2563eb','#059669','#7c3aed'])
    for j,(value,p) in enumerate(zip(values,pred)):axes[1].text(j,value+.015,f'判定：{p}',ha='center',fontsize=10)
    axes[1].set(xticks=range(4),xticklabels=['確信度重み','上限25%','確率の均等平均','線形スコア平均'],ylim=(0,.55),ylabel='正解「低」の予測確率',title='重みを均等にしても高判定は残る');axes[1].tick_params(axis='x',rotation=15)
    fig.suptitle('図2　短い無回答の影響は、重みの大きさだけでは説明できない',fontsize=14)
    fig.text(.5,.005,'P012は筆記得点ラベル「低」。q2・q3・q5は不明表現を含む。追加8名で選んだ救済ルールとして採用したものではない。',ha='center',fontsize=9);fig.tight_layout(rect=(0,.04,1,.94));save(fig,'図2_P012_重み制限と判定')
    metrics=pd.read_csv(OUT/'aggregation/metrics.csv');fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for ax,scope,title in zip(axes,['all28_LOPO','old20_to_new8'],['28名LOPO','旧20名→追加8名']):
        sub=metrics[(metrics.scope==scope)&(metrics.family=='fusion')];base=sub[(sub.method=='confidence')&~sub.calibrated].iloc[0];cal=sub[sub.method=='post_person_temperature'].iloc[0]
        ax.bar([0,1],[base.nll,cal.nll],color=['#2563eb','#d97706'])
        for j,r in enumerate([base,cal]):ax.text(j,r.nll+.02,f'NLL {r.nll:.3f}\n{r.correct}/{r.n}名正解',ha='center',fontsize=10)
        ax.set(xticks=[0,1],xticklabels=['校正なし','最終確率の温度校正'],ylim=(0,1.65),ylabel='NLL（小さいほど良い）',title=title)
    fig.suptitle('図3　確率の校正と分類の改善は同じではない',fontsize=14)
    fig.text(.5,.005,'温度は学習側OOFだけで推定。最終確率の温度変換はargmaxを変えない。追加群では確率の評価も悪化。',ha='center',fontsize=10);fig.tight_layout(rect=(0,.05,1,.94));save(fig,'図3_確率校正_目的の違い')
    lp=pd.read_csv(OUT/'feasibility/summary.csv');lp=lp[lp.scope=='old20_to_new8'];fig,ax=plt.subplots(figsize=(10,4.6));fams=['text','audio','fusion','fusion_activity'];names=['テキスト2値','音声3特徴','テキスト＋音声','さらに活動量S']
    for j,(constraint,label,color) in enumerate([('unrestricted','重みを自由にした診断上限','#9ca3af'),('cap025','各回答上限25%の診断上限','#2563eb')]):
        val=[int(lp[(lp.family==f)&(lp.constraint==constraint)].oracle_possible.iloc[0]) for f in fams];ax.bar(np.arange(4)+(j-.5)*.26,val,width=.26,label=label,color=color)
    actual=[int(lp[(lp.family==f)&(lp.constraint=='unrestricted')].baseline_correct.iloc[0]) for f in fams];ax.plot(np.arange(4),actual,'o-',color='#dc2626',label='従来重みの実測正解人数')
    ax.set(xticks=range(4),xticklabels=names,ylim=(0,8.9),yticks=range(9),ylabel='8名中の人数',title='図4　重みを変えるだけで正解にできる余地を診断');ax.legend(fontsize=9,loc='lower left')
    fig.text(.5,.005,'上限は正解ラベルを使って線形計画法で求めた参考値。実現した推定精度でも、未知参加者への性能でもない。',ha='center',fontsize=10);fig.tight_layout(rect=(0,.05,1,1));save(fig,'図4_集約の修正余地_正解使用の診断')
    print('Four figure sets generated',flush=True)
if __name__=='__main__':main()
