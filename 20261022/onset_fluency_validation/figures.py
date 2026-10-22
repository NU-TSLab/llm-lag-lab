from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent;FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
ON='response_onset_latency_seconds';d=pd.read_csv(OUT/'participant_means.csv')
names={'A_onset':'A 待ち時間のみ','B_speed':'B ＋発話速度','C_pause_filler':'C ＋無音・フィラー','D_prosody':'D ＋韻律','E_combined':'E 組合せ','F_interactions':'F ＋交互作用','G_no_onset':'G 待ち時間なし','H_legacy3':'H 従来3特徴','B_articulation':'B補助 ＋調音速度','C_pause_only':'C補助 ＋無音のみ'}
def save(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=240,bbox_inches='tight');fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def scatter(x,y,xlabel,ylabel,name):
    fig,ax=plt.subplots(figsize=(6.7,4.5))
    for group,mark in [('old20','o'),('new8','^')]:
        z=d[d.cohort==group];ax.scatter(z[x],z[y],marker=mark,label='旧20名' if group=='old20' else '新8名',alpha=.8,s=45)
    ax.set(xlabel=xlabel,ylabel=ylabel,title='被験者28名：各6回答の平均値（記述解析）');ax.legend();ax.grid(alpha=.2)
    fig.text(.5,-.02,'待ち時間は録音開始からの近似値。テスト得点は読解後の測定。',ha='center',fontsize=9);save(fig,name)
scatter(ON,'test_score','先頭活動待ち時間（秒）','テスト得点','01_待ち時間と得点')
scatter('speech_rate','test_score','発話速度（推定モーラ／秒）','テスト得点','02_発話速度と得点')
scatter(ON,'pause_ratio','先頭活動待ち時間（秒）','内部無音比率','03_待ち時間と無音比率')
fig,axes=plt.subplots(2,3,figsize=(10,6))
for ax,f,title in zip(axes.flat,[ON,'speech_rate','pause_ratio','filler_rate','f0_cv','active_db_sd'],['待ち時間（秒）','推定モーラ／秒','内部無音比率','フィラー候補／分','F0変動係数','活動中音量SD（dB）']):
    ax.boxplot([d[d.true_label==k][f] for k in ['低','中','高']],tick_labels=['低 n=12','中 n=9','高 n=7']);ax.set_title(title);ax.grid(axis='y',alpha=.2)
fig.suptitle('被験者28名・各6回答の平均：ラベル別の特徴分布');fig.tight_layout();save(fig,'04_理解度群の特徴分布')
met=pd.read_csv(OUT/'metrics.csv');main=met[(met.correction=='baseline_question')&(met['mode']=='audio_features')];order=list(names)
fig,axes=plt.subplots(1,3,figsize=(14,5.5),sharey=True)
for ax,ev,title in zip(axes,['old20_LOPO','all28_LOPO','old20_to_new8'],['旧20名LOPO','28名LOPO','旧20名で学習→新8名']):
    z=main[main.evaluation==ev].set_index('model').loc[order];ax.barh(np.arange(len(z)),z.accuracy*100,color='#4477aa');ax.set(yticks=np.arange(len(z)),yticklabels=[names[x] for x in order],xlim=(0,100),xlabel='被験者単位 Accuracy（%）',title=title);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
fig.suptitle('通常会話＋質問補正／固定C=0.1／被験者分離');fig.tight_layout();save(fig,'05_モデル性能比較')
c=pd.read_csv(OUT/'model_comparisons.csv');c=c[(c.evaluation=='all28_LOPO')&(c.correction=='baseline_question')&(c['mode']=='audio_features')].set_index('model').loc[order]
fig,ax=plt.subplots(figsize=(9,5));xx=np.arange(len(c));ax.bar(xx-.18,c.improved,.36,label='不正解→正解');ax.bar(xx+.18,c.worsened,.36,label='正解→不正解');ax.set(xticks=xx,xticklabels=[names[x] for x in order],ylabel='被験者数',title='28名LOPO：A（待ち時間のみ）からの変化');plt.setp(ax.get_xticklabels(),rotation=35,ha='right');ax.legend();fig.tight_layout();save(fig,'06_正誤の変化')
l=pd.read_csv(OUT/'long_onset_comparisons.csv');l=l[l.evaluation=='all28_LOPO'].set_index('model').loc[order]
fig,ax=plt.subplots(figsize=(9,5));ax.bar(xx,l.new_accuracy*100,color='#4477aa');ax.axhline(l.baseline_accuracy.iloc[0]*100,color='#cc6677',ls='--',label='待ち時間のみ');ax.set(xticks=xx,xticklabels=[names[x] for x in order],ylim=(0,100),ylabel='回答単位の参加者ラベル一致率（%）',title=f'28名LOPO：長い待ち時間の{int(l.answers.iloc[0])}回答・{int(l.participants.iloc[0])}名');plt.setp(ax.get_xticklabels(),rotation=35,ha='right');ax.legend();fig.text(.5,-.02,'長い＝学習側の75パーセンタイル超。回答内容の正解率ではない。',ha='center');fig.tight_layout();save(fig,'07_長い待ち時間の回答比較')
print('7図のPNG・PDFを保存しました')
