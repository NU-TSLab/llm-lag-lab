"""既存CSVから論文用の診断図を再生成する。"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
FIG=OUT/'figures'
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.unicode_minus':False})
COLOR={'低':'#d95f02','中':'#7570b3','高':'#1b9e77'}
LABEL={'continuous_speech_mean_seconds':'平均連続発話時間（秒）',
       'internal_speech_ratio':'内部発話割合', 'pause_mean':'内部ポーズ平均時間（秒）'}

def save(name):
    plt.tight_layout()
    plt.savefig(FIG/name,dpi=220,bbox_inches='tight')
    plt.savefig(FIG/name.replace('.png','.pdf'),bbox_inches='tight')
    plt.close()

def main():
    means=pd.read_csv(OUT/'participant_means.csv')
    corr=pd.read_csv(OUT/'three_feature_correlation_matrix.csv',index_col=0)
    metrics=pd.read_csv(OUT/'metrics.csv')
    sens=pd.read_csv(OUT/'vad_sensitivity_features.csv')
    paired=pd.read_csv(OUT/'paired_comparisons.csv')
    for f in LABEL:
        fig,ax=plt.subplots(figsize=(6.4,4.0))
        for (cohort,label),g in means.groupby(['cohort','true_label']):
            ax.scatter(g[f],g.test_score,s=55 if cohort=='new8' else 34,
                       color=COLOR[label],marker='s' if cohort=='new8' else 'o',
                       alpha=.86,label=f'{"新8名" if cohort=="new8" else "旧20名"}・{label}')
        ax.set(xlabel=LABEL[f],ylabel='読解後ペーパーテスト得点',
               title=f'{LABEL[f]}と得点（28名、各6回答の平均）')
        ax.legend(ncol=3,fontsize=8,loc='best')
        save('散布図_'+f+'.png')
    fig,ax=plt.subplots(figsize=(5.2,4.5))
    mat=corr.loc[list(LABEL),list(LABEL)].to_numpy()
    im=ax.imshow(mat,vmin=-1,vmax=1,cmap='RdBu_r')
    for i in range(3):
        for j in range(3):ax.text(j,i,f'{mat[i,j]:+.2f}',ha='center',va='center',color='black',fontsize=12)
    ax.set(xticks=range(3),yticks=range(3),xticklabels=['連続発話','内部発話割合','平均ポーズ'],
           yticklabels=['連続発話','内部発話割合','平均ポーズ'],title='3特徴間のSpearman相関（28名）')
    fig.colorbar(im,ax=ax,label='順位相関係数')
    save('3特徴_相関ヒートマップ.png')
    raw=pd.read_csv(OUT/'answer_features_168.csv')
    fig,axs=plt.subplots(1,2,figsize=(10.2,4.2))
    for ax,col,title in zip(axs,['run_mean','pause_mean'],['回答ごとの平均連続発話時間','回答ごとの平均内部ポーズ時間']):
        arrays=[raw.loc[raw.true_label.eq(label),col].dropna().to_numpy() for label in COLOR]
        bp=ax.boxplot(arrays,patch_artist=True,showfliers=False)
        for patch,color in zip(bp['boxes'],COLOR.values()):patch.set_facecolor(color);patch.set_alpha(.65)
        ax.set(xticks=[1,2,3],xticklabels=list(COLOR),ylabel='秒',title=title+'（168回答）')
    save('発話区間とポーズの分布.png')
    valid=raw[raw.post2_speech_ratio.notna()]
    fig,ax=plt.subplots(figsize=(5.8,4.2))
    arrays=[valid.loc[valid.true_label.eq(label),'post2_speech_ratio'].to_numpy() for label in COLOR]
    bp=ax.boxplot(arrays,patch_artist=True,showfliers=False)
    for patch,color in zip(bp['boxes'],COLOR.values()):patch.set_facecolor(color);patch.set_alpha(.65)
    ax.set(xticks=[1,2,3],xticklabels=[f'{x}\nn={len(v)}' for x,v in zip(COLOR,arrays)],ylim=(0,1),
           ylabel='ポーズ直後2秒のVAD活動割合',title='1秒以上のポーズ直後（利用可能132/168回答）')
    save('長いポーズ直後の発話活動.png')
    fig,ax=plt.subplots(figsize=(5.8,4.2))
    arrays=[raw.loc[raw.true_label.eq(label),'early_pause_fraction'].dropna().to_numpy() for label in COLOR]
    bp=ax.boxplot(arrays,patch_artist=True,showfliers=False)
    for patch,color in zip(bp['boxes'],COLOR.values()):patch.set_facecolor(color);patch.set_alpha(.65)
    ax.set(xticks=[1,2,3],xticklabels=[f'{x}\nn={len(v)}' for x,v in zip(COLOR,arrays)],ylim=(0,1),
           ylabel='内部ポーズのうち回答開始後3秒内の時間割合',title='ポーズの粗い時間位置（文節境界ではない）')
    save('回答前半のポーズ割合.png')
    g=sens.groupby('setting',sort=False)[['continuous_speech_mean_seconds','internal_speech_ratio','pause_mean']].median()
    fig,axs=plt.subplots(1,3,figsize=(11.5,3.7))
    for ax,col in zip(axs,LABEL):
        ax.plot(np.arange(len(g)),g[col].to_numpy(),marker='o')
        ax.set(xticks=np.arange(len(g)),xticklabels=list(g.index),title=LABEL[col],xlabel='VAD設定')
        ax.tick_params(axis='x',labelrotation=40)
    fig.suptitle('VAD設定による3特徴の中央値の変化（168回答、+3dBは167件有効）')
    save('VAD感度_特徴中央値.png')
    selected=['A_time3','A_plus_onset','A_original3','B_artic_repeat','C_location',
              'D_distribution','E_postpause','F_combined','G_SPN','G_SPN_onset']
    data=metrics[(metrics.experiment=='main')&metrics.model.isin(selected)]
    fig,ax=plt.subplots(figsize=(8.2,5.2))
    for ev,ofs,color in [('old20_LOPO',-.22,'#1b9e77'),('all28_LOPO',0,'#7570b3'),('old20_to_new8',.22,'#d95f02')]:
        vals=data[data.evaluation==ev].set_index('model').reindex(selected).accuracy.to_numpy()
        ax.bar(np.arange(len(selected))+ofs,vals,width=.22,color=color,label=ev)
    ax.set(xticks=np.arange(len(selected)),xticklabels=selected,ylim=(0,1),ylabel='被験者単位Accuracy',
           title='モデル比較（各LOPOは被験者を完全分離）')
    ax.tick_params(axis='x',labelrotation=45);ax.legend(fontsize=8)
    save('モデル別_accuracy.png')
    data=paired[(paired.experiment=='main')&(paired.evaluation=='all28_LOPO')&paired.model.isin(selected)]
    fig,ax=plt.subplots(figsize=(7.2,4.4))
    x=np.arange(len(data));ax.barh(x-.17,data.improved,height=.34,label='改善',color='#1b9e77')
    ax.barh(x+.17,-data.worsened,height=.34,label='悪化',color='#d95f02')
    ax.set(yticks=x,yticklabels=data.model,xticks=np.arange(-8,11,2),xlabel='A_time3から変化した被験者数',
           title='28名LOPO：改善と悪化の両方を表示')
    ax.axvline(0,color='black',linewidth=.5);ax.legend();save('改善悪化の対.png')

if __name__=='__main__':main()
