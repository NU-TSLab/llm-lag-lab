"""Data-driven scientific figures, exclusively new PNG/PDF/SVG files."""
from common import *
os.environ['MPLCONFIGDIR']=str(OUT/'runtime_cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
COLORS=['#6b7280','#2563eb','#d97706','#059669','#9333ea']

def save(fig,name):
    for ext in ['png','pdf','svg']:
        path=new_path(f'figures/{name}.{ext}');fig.savefig(path,dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def main():
    d=Data();m=pd.read_csv(OUT/'main/metrics.csv');sparse=pd.read_csv(OUT/'text_control/metrics.csv');length=pd.read_csv(OUT/'text_length/metrics.csv')
    # 1. The unit and definition of ground truth actually differ.
    old=d.g['d'][['participant_id','question_id','true_label']].merge(d.frame[['participant_id','question_id','answer_label']],on=['participant_id','question_id'],validate='one_to_one')
    cm=confusion_matrix(old.true_label,old.answer_label,labels=LABELS);fig,ax=plt.subplots(1,2,figsize=(11,4.4))
    ax[0].imshow(cm,cmap='Blues',vmin=0,vmax=40)
    for i in range(3):
        for j in range(3):ax[0].text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=18,color='white' if cm[i,j]>25 else 'black')
    ax[0].set(xticks=range(3),xticklabels=LABELS,yticks=range(3),yticklabels=LABELS,xlabel='回答内容のAI暫定ラベル',ylabel='被験者のテスト得点ラベル',title=f'異なる正解基準の一致：{np.trace(cm)}/168件')
    count=pd.crosstab(d.frame.question_id,d.frame.answer_label).reindex(columns=LABELS,fill_value=0)
    bottom=np.zeros(6)
    for j,label in enumerate(LABELS):
        values=count[label].to_numpy();ax[1].bar(np.arange(6),values,bottom=bottom,label=label,color=COLORS[j]);bottom+=values
    ax[1].set(xticks=range(6),xticklabels=[f'q{i+1}' for i in range(6)],ylabel='回答数',ylim=(0,32),title='設問別の回答内容ラベル分布');ax[1].legend(ncol=3,loc='upper center')
    fig.suptitle('図1　被験者全体の得点と、各回答の正しさは同一ではない',fontsize=14);fig.tight_layout();save(fig,'図1_正解基準と設問分布')
    # 2. Matched models: same nested participant selection, not best setting per panel.
    specs=[(m,'question_text','難易度2値＋設問'),(m,'question_fusion','同じ入力＋音声3特徴'),(m,'question_fusion_activity','さらに発話活動量'),(length,'q_text_length_noanswer','難易度＋文字数・不明表現＋設問'),(sparse,'q_tfidf','文字列TF-IDF＋設問')]
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.2),sharex=True)
    for ax,scope,title in zip(axes,['all28_LOPO','old20_to_new8'],['28名LOPO：168回答','旧20名で学習→追加8名：48回答']):
        vals=[];labels=[]
        for source,family,label in specs:
            row=source[(source.scope==scope)&(source.stage=='nested')&(source.family==family)].iloc[0];vals.append(row.accuracy*100);labels.append(f'{row.correct}/{row.n}')
        y=np.arange(len(specs));ax.barh(y,vals,color=COLORS)
        for i,(v,t) in enumerate(zip(vals,labels)):ax.text(v+1,i,f'{v:.1f}% ({t})',va='center',fontsize=10)
        ax.set(yticks=y,yticklabels=[s[2] for s in specs],xlim=(0,99),xlabel='回答単位Accuracy（%）',title=title);ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    axes[1].tick_params(labelleft=False)
    fig.suptitle('図2　音声の追加効果は、テキスト側の入力にも依存する',fontsize=14)
    fig.text(.5,.005,'正解：新規AI内容ラベル。C・クラス重みは学習側の被験者LOPOで選択。追加8名も既に探索で参照済み。',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.045,1,.95));save(fig,'図2_回答単位_対照モデル比較')
    # 3. Net benefit can hide both rescues and harm.
    pairs=pd.read_csv(OUT/'paired/comparisons.csv');sub=pairs[(pairs.scope=='old20_to_new8')&(pairs.stage=='nested')]
    wanted=[('main','question_fusion','音声3特徴'),('main','question_fusion_activity','音声3特徴＋活動量'),('main','question_fusion_temporal5','さらにポーズ頻度'),('text_length','q_text_length_audio','文字数対照＋音声3特徴'),('text_control','q_tfidf_audio','TF-IDF対照＋音声3特徴')]
    fig,ax=plt.subplots(figsize=(10,4.5));labs=[]
    for i,(origin,right,label) in enumerate(wanted):
        row=sub[(sub.origin==origin)&(sub.right==right)].iloc[0];ax.barh(i,row.rescued,color='#059669',label='不正解→正解' if i==0 else None);ax.barh(i,-row.harmed,color='#dc2626',label='正解→不正解' if i==0 else None)
        ax.text(row.rescued+.15,i,str(row.rescued),va='center');ax.text(-row.harmed-.15,i,str(row.harmed),va='center',ha='right');labs.append(label)
    ax.set(yticks=range(len(wanted)),yticklabels=labs,xlim=(-12,8),xlabel='悪化した回答数 ←　→ 改善した回答数',title='図3　追加8名・48回答で、音声が改善／悪化させた件数');ax.axvline(0,color='black',lw=.8);ax.invert_yaxis();ax.legend(loc='lower right');fig.tight_layout();save(fig,'図3_追加8名_改善と悪化')
    # 4. Associations, no causal interpretation; explicitly reflect uncertainty.
    before=pd.read_csv(OUT/'association/fixed_effects_results.csv');after=pd.read_csv(OUT/'association/length_controlled_results.csv');features=['log_onset','log_continuous','internal_ratio','log_activity','log_pause_frequency']
    labels=['発声待ち時間（対数）','連続発話時間（対数）','内部発話割合','発話活動量（対数）','ポーズ頻度（対数）']
    fig,ax=plt.subplots(figsize=(9,5))
    for offset,source,lo,hi,label,color in [(-.13,before,'person_bootstrap_low','person_bootstrap_high','難易度2値で調整','#2563eb'),(.13,after,'bootstrap_low','bootstrap_high','さらに文字数・不明表現で調整','#d97706')]:
        z=source[source.profile=='primary'].set_index('feature').loc[features];beta=z.coefficient.to_numpy();lower=z[lo].to_numpy();upper=z[hi].to_numpy()
        # The observed estimate need not be inside a percentile interval; draw endpoints directly.
        ax.hlines(np.arange(5)+offset,lower,upper,color=color,lw=2);ax.plot(beta,np.arange(5)+offset,'o',color=color,label=label)
    ax.axvline(0,color='black',lw=.8);ax.set(yticks=range(5),yticklabels=labels,xlabel='標準化特徴1SDあたりの内容評価点（0/1/2）との関連',title='図4　同じ人・設問の違いを調整した音声と回答内容の関連');ax.invert_yaxis();ax.legend(loc='lower right',fontsize=9)
    fig.text(.5,.005,'28名・168回答。点：固定効果回帰係数。線：参加者単位3,000回ブートストラップ95%区間。因果効果ではない。',ha='center',fontsize=9);fig.tight_layout(rect=(0,.04,1,1));save(fig,'図4_音声関連_文字数調整前後')
    # 5. The grader's interpretation changes the sign of the apparent benefit.
    sens=pd.read_csv(OUT/'sensitivity/label_metrics.csv');primary=m.copy();primary['profile']='primary';sens=pd.concat([sens,primary],ignore_index=True)
    profiles=['primary','technical_strict','core_tolerant','prior_ai'];families=['question_fusion','question_fusion_activity','question_fusion_temporal5'];plabels=['今回の暫定採点','技術説明を厳密化','核心の表現を許容','以前のAI採点']
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
    for ax,scope,title in zip(axes,['all28_LOPO','old20_to_new8'],['28名LOPO（168回答）','旧20名→追加8名（48回答）']):
        z=sens[(sens.scope==scope)&(sens.stage=='nested')]
        for j,(family,label) in enumerate(zip(families,['音声3特徴','＋発話活動量','＋ポーズ頻度'])):
            gains=[]
            for profile in profiles:
                part=z[z.profile==profile].set_index('family');gains.append(int(part.loc[family,'correct']-part.loc['question_text','correct']))
            ax.bar(np.arange(4)+(j-1)*.23,gains,width=.23,color=COLORS[j+1],label=label)
        ax.axhline(0,color='black',lw=.8);ax.set(xticks=range(4),xticklabels=plabels,title=title,ylabel='同じテキスト入力から増減した正解回答数');ax.tick_params(axis='x',rotation=20)
    axes[0].legend(fontsize=9);fig.suptitle('図5　音声の追加効果は、採点基準の違いでも変化する',fontsize=14)
    fig.text(.5,.005,'全てAIの暫定採点・派生基準。独立した人間評価者間の一致度ではない。精度が高い採点基準を正式採用しない。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.95));save(fig,'図5_採点基準による追加効果の変動')
    # 6. repeated group splits: descriptive, not independent replications.
    rep=pd.read_csv(OUT/'repeated_cv/metrics.csv');pivot=rep.pivot(index='repeat',columns='family',values='accuracy');fig,ax=plt.subplots(figsize=(9,4.6))
    order=['question_fusion','question_fusion_activity','question_fusion_temporal5'];values=[100*(pivot[f]-pivot.question_text).to_numpy() for f in order]
    ax.boxplot(values,tick_labels=['音声3特徴','＋発話活動量','＋ポーズ頻度'],showfliers=False)
    for j,v in enumerate(values):ax.scatter(np.ones(len(v))*(j+1)+np.linspace(-.09,.09,len(v)),v,s=15,alpha=.6,color=COLORS[j+1])
    ax.axhline(0,color='black',lw=.8);ax.set(ylabel='テキスト対照との差（パーセントポイント）',title='図6　被験者の分け方を変えた場合の音声追加効果')
    fig.text(.5,.005,'28名・168回答、30回の被験者4分割CV。各学習内3分割でC・重みを選択。同じ人を再利用する記述的感度分析。',ha='center',fontsize=9);fig.tight_layout(rect=(0,.04,1,1));save(fig,'図6_被験者分割の感度')
    # Exact example table, without identifying original names.
    case=pd.read_csv(OUT/'casebook/logit_decomposition.csv');select=case[(case.scope=='old20_to_new8')&(((case.participant_id=='P002')&(case.question_id=='q3'))|((case.participant_id=='P007')&(case.question_id=='q1'))|((case.participant_id=='P018')&(case.question_id=='q1')))]
    vals=[]
    for r in select.itertuples():vals.append([f'{r.participant_id}・{r.question_id}',r.truth,r.text_predicted,r.fusion_predicted,f'{100*r.internal_ratio:.1f}%',f'{r.activity_seconds:.2f}秒',f'{r.onset_seconds:.2f}秒'])
    fig,ax=plt.subplots(figsize=(11,2.5));ax.axis('off');tab=ax.table(cellText=vals,colLabels=['回答ID','内容ラベル','テキスト','音声追加後','内部発話割合','発話活動量','発声待ち'],loc='center',cellLoc='center');tab.auto_set_font_size(False);tab.set_fontsize(11);tab.scale(1,1.9)
    ax.set_title('表1　短い無回答も、正しい説明も、音声追加で誤る場合がある',pad=20)
    fig.text(.5,.02,'旧20名学習→追加8名。P002・q3は「わかんないです」。音声活動は説明内容の正しさそのものではない。',ha='center',fontsize=10);save(fig,'表1_具体的な誤推定例')
    print('7 figure sets created as PNG/PDF/SVG',flush=True)
if __name__=='__main__':main()
