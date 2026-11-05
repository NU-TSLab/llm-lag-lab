from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':font.get_name(),'font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42})
F=OUT/'figures';F.mkdir(exist_ok=True)
def export(fig,name):
    fig.savefig(F/(name+'.png'),dpi=240,bbox_inches='tight',facecolor='white')
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig)
def feasibility():
    d=pd.read_csv(OUT/'step1/feasible_intervals.csv');d=d[(d.scope=='old20_to_new8')&(d.calibration=='training_only_temperature')].sort_values('participant_id')
    gate=pd.read_csv(ROOT/'20261105/selective_audio_gate/participant_decisions.csv');gate=gate[gate.scope=='old20_to_new8'].set_index('participant_id')
    fig,ax=plt.subplots(figsize=(8.5,4.6))
    for i,r in enumerate(d.itertuples()):
        if r.mix_possible:ax.plot([r.w_lower,r.w_upper],[i,i],color='#258a69',lw=9,solid_capstyle='butt')
        else:ax.text(.5,i,'どの比率でも正解不可',ha='center',va='center',color='#bb3e3e',bbox=dict(facecolor='white',edgecolor='none'))
        z=gate.loc[r.participant_id];ax.scatter(z.audio_weight,i,c='#333333',marker='|',s=220,zorder=4)
    ax.set_yticks(range(len(d)),[f'{r.participant_id}（正解：{r.truth}）' for r in d.itertuples()]);ax.invert_yaxis();ax.set_xlim(-.02,1.02)
    ax.set_xlabel('音声の混合比率（0＝テキストのみ、1＝音声のみ）');ax.set_title('追加8名：現在の確率を混ぜて正解にできる範囲')
    ax.grid(axis='x',alpha=.25);fig.subplots_adjust(bottom=.27);fig.text(.5,.015,'緑：正解となる比率の区間　黒線：既存切替の実使用比率\n旧20名で学習→追加8名。正解を使った診断であり、実用精度の上限保証ではない。',ha='center',fontsize=9)
    export(fig,'図1_確率混合の救済可能範囲')
def step3():
    m=pd.read_csv(OUT/'step3/evaluation/metrics.csv')
    methods=['text','fusion_relative_all','fusion_relative_all__rhythm','fusion_relative_all__position','fusion_relative_all__both','nested_fusion']
    names=['テキスト','従来統合','＋リズム4','＋位置3','＋両方7','学習側で選択']
    fig,axs=plt.subplots(1,2,figsize=(12,5.2),sharey=True)
    for ax,scope,title in zip(axs,['all28_LOPO','old20_to_new8'],['28名の被験者LOPO','旧20名で学習→追加8名']):
        z=m[m.scope==scope].set_index('method').loc[methods]
        bars=ax.bar(range(len(z)),100*z.accuracy,color=['#858c99','#3562a6','#338e8e','#8d6bb0','#cb9760','#4b954c'])
        for b,row in zip(bars,z.itertuples()):ax.text(b.get_x()+b.get_width()/2,b.get_height()+1,f'{row.correct}/{row.n}',ha='center',fontsize=9)
        ax.set_xticks(range(len(z)),names,rotation=25,ha='right');ax.set_title(title);ax.set_ylim(0,105);ax.grid(axis='y',alpha=.2)
    axs[0].set_ylabel('正解率（%）');fig.subplots_adjust(bottom=.30);fig.text(.5,.015,'固定LR C=.1、質問中央値補正、6回答の確信度加重平均。位置特徴は未聴取の自動候補。\n「学習側で選択」は特徴ブロックとCを学習側LOPOだけで選択。全対象は既に探索済み。',ha='center',fontsize=9)
    export(fig,'図2_追加特徴の精度比較')
    q=pd.read_csv(OUT/'step3/answer_position_features.csv');fig,ax=plt.subplots(figsize=(7,4))
    groups=['old20','new8'];width=.32;x=np.arange(2)
    for off,col,label,color in [(-width/2,'automatic_qc_pass','位置特徴の自動QC通過','#447ebc'),(width/2,'post_within_pause_mora_rate_proxy','ポーズ後話速近似が測定可能','#dc9a45')]:
        ns=[];totals=[]
        for group in groups:
            z=q[q.cohort==group];ns.append(int(z[col].sum()) if col=='automatic_qc_pass' else int(z[col].notna().sum()));totals.append(len(z))
        bars=ax.bar(x+off,np.array(ns)/totals*100,width,label=label,color=color)
        for b,n,t in zip(bars,ns,totals):ax.text(b.get_x()+b.get_width()/2,b.get_height()+1,f'{n}/{t}',ha='center')
    ax.set_xticks(x,['旧20名・120回答','追加8名・48回答']);ax.set_ylim(0,110);ax.set_ylabel('回答の割合（%）');ax.set_title('ポーズ位置情報の利用可能性');ax.legend(fontsize=9,loc='upper right');ax.grid(axis='y',alpha=.2)
    fig.subplots_adjust(bottom=.22);fig.text(.5,.015,'自動QC通過は、人手による時刻・節境界の正しさを保証しない。',ha='center',fontsize=9);export(fig,'図3_位置特徴の測定可能率')
def step4():
    m=pd.read_csv(OUT/'step4/metrics.csv');views=['text','audio_original','fusion_original','fusion_extended'];names=['テキスト','音声3','テキスト＋音声3','拡張入力']
    fig,axs=plt.subplots(1,2,figsize=(11,5.2),sharey=True);x=np.arange(4);width=.34
    for ax,scope,title in zip(axs,['all28_LOPO','old20_to_new8'],['28名の被験者LOPO','旧20名で学習→追加8名']):
        for offset,model,color in [(-width/2,'LR','#778ca7'),(width/2,'TabICL','#29877c')]:
            z=m[m.scope==scope].set_index('method').loc[[model+'_'+v for v in views]]
            bars=ax.bar(x+offset,100*z.accuracy,width,label=model,color=color)
            for b,r in zip(bars,z.itertuples()):ax.text(b.get_x()+b.get_width()/2,b.get_height()+1,f'{r.correct}/{r.n}',ha='center',fontsize=9)
        ax.set_xticks(x,names,rotation=15,ha='right');ax.set_title(title);ax.set_ylim(0,105);ax.grid(axis='y',alpha=.2);ax.legend()
    axs[0].set_ylabel('正解率（%）');fig.subplots_adjust(bottom=.30);fig.text(.5,.015,'両分類器とも、6回答の特徴を先に平均した同一の被験者表を使用。\n従来の回答確率加重平均とは入力単位が異なる。TabICLv2：8アンサンブル・CPU・微調整なし。',ha='center',fontsize=9);export(fig,'図4_同一入力表のLRとTabICL比較')
def main():
    feasibility()
    if (OUT/'step3/evaluation/metrics.csv').exists():step3()
    if (OUT/'step4/metrics.csv').exists():step4()
    log('figures saved')
if __name__=='__main__':main()
