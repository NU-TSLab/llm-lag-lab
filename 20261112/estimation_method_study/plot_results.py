from research import *
os.environ['MPLCONFIGDIR']=str(OUT/'runtime_cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none',
                     'axes.spines.top':False,'axes.spines.right':False})


def save(fig,name):
    only=os.environ.get('ESTIMATION_FIGURE_ONLY')
    if only and not name.startswith('図'+only+'_'):
        plt.close(fig);return
    name+=os.environ.get('ESTIMATION_FIGURE_SUFFIX','')
    for ext in ['png','pdf','svg']:fig.savefig(new_path(f'figures/{name}.{ext}'),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)


PANEL=[('main:legacy_answer_lr:text:fixed','従来テキスト'),
       ('main:legacy_answer_lr:fusion:fixed','従来の特徴量統合'),
       ('main:lr_mean:fusion:nested','参加者平均LR'),
       ('main:bag_kernel:fusion:nested','集合カーネル'),
       ('main:spline_gam:fusion:nested','加法スプライン'),
       ('foundation:tabpfn35fast_class:fusion','TabPFN-3.5-Fast'),
       ('recipes:full_native8:fusion','TabPFN-3.5通常版'),
       ('ssl:lr_mean:fusion_wavlm_diff3:nested','従来統合＋WavLM'),
       ('stacking:OOF_Brier_L2_0.1','OOF凸結合'),
       ('controls:lr_person_weight1:raw_run','過去の補正なし1特徴LR')]


def main():
    metrics=pd.read_csv(OUT/'comparisons/all_metrics.csv');pred=pd.read_csv(OUT/'comparisons/all_predictions.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,6),sharey=True)
    for ax,scope,title in zip(axes,['all28_LOPO','old20_to_new8'],['全28名LOPO','旧20名学習 → 追加8名']):
        z=metrics[metrics.scope==scope].set_index('variant')
        values=[100*z.loc[key,'accuracy'] for key,label in PANEL]
        colors=['#8799a3','#24668d']+['#85b7c9']*7+['#dfaa6d']
        ax.barh(np.arange(len(PANEL)),values,color=colors)
        for i,(key,label) in enumerate(PANEL):ax.text(values[i]+1,i,f"{int(z.loc[key,'correct'])}/{int(z.loc[key,'n'])}",va='center',fontsize=10)
        ax.set_xlim(0,104);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('Accuracy（%）');ax.set_title(title)
        ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_yticks(np.arange(len(PANEL)),[label for key,label in PANEL]);axes[0].invert_yaxis()
    fig.suptitle('推定方法の比較：同じ人を分離して評価')
    fig.text(.5,.015,'正解は被験者の得点クラスP。方式全体の比較であり、入力単位・学習目標が同一とは限らない。\n'
             '追加8名は低5・中3・高0、既に探索済み。未知参加者への確定精度ではない。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.08,1,.96));save(fig,'図1_推定方法別_正解人数')

    picks=[PANEL[0],PANEL[1],PANEL[5],PANEL[-1]]
    fig,axes=plt.subplots(2,4,figsize=(11.4,8.6))
    for row,(scope,rlabel) in enumerate([('all28_LOPO','28名LOPO'),('old20_to_new8','旧20名→追加8名')]):
        for col,(key,label) in enumerate(picks):
            ax=axes[row,col];z=metrics[(metrics.scope==scope)&(metrics.variant==key)].iloc[0];cm=np.array(json.loads(z.cm))
            ax.imshow(cm,cmap='Blues',vmin=0,vmax=12 if row==0 else 5)
            for i in range(3):
                for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>(6 if row==0 else 2.5) else 'black',fontsize=13)
            ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS);ax.set_xlabel('予測')
            if col==0:ax.set_ylabel(rlabel+'\n正解')
            ax.set_title(label+f"\n{int(z.correct)}/{int(z.n)}名",fontsize=10)
    fig.suptitle('被験者単位の混同行列（行：正解、列：予測）')
    fig.text(.5,.01,'追加8名に高の正解例はない。Pの推定であり、回答内容Qの正誤とは異なる。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.96),h_pad=4.0,w_pad=1.8);save(fig,'図2_混同行列_主方式比較')

    score=pd.read_csv(OUT/'foundation/predictions.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4.7),sharex=True,sharey=True)
    for ax,scope,title in zip(axes,['all28_LOPO','old20_to_new8'],['全28名LOPO','旧20名→追加8名']):
        z=score[(score.scope==scope)&(score.family=='fusion')&(score.method=='tabpfn35fast_score')]
        for label,color in zip(LABELS,['#3679a7','#d5a146','#b35c61']):
            g=z[z.truth==label];ax.scatter(g.actual_score,g.score,c=color,label=label,s=40,edgecolors='white')
        for cut in [36,56]:ax.axhline(cut,color='#888',linestyle='--',linewidth=.8);ax.axvline(cut,color='#888',linestyle='--',linewidth=.8)
        ax.plot([0,100],[0,100],color='#666',linewidth=.8);ax.set_xlim(15,90);ax.set_ylim(15,90)
        ax.set_xlabel('正式テスト得点（点）');ax.set_title(title);ax.grid(alpha=.15)
    axes[0].set_ylabel('TabPFN予測得点（点）');axes[1].legend(title='正解クラス',loc='upper left')
    fig.suptitle('得点誤差が小さくても、分類境界を越えると誤分類になる')
    fig.text(.5,.01,'境界36・56点は変更していない。8名は参照済み診断群。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.94));save(fig,'図3_得点回帰と分類境界')

    z=pred[pred.scope=='old20_to_new8'];ids=sorted(z.participant_id.unique());truth=z.groupby('participant_id').truth.first()
    picks=[PANEL[i] for i in [0,1,2,3,5,7,8,9]]
    cells=[];correct=[]
    for pid in ids:
        vals=[z[(z.participant_id==pid)&(z.variant==key)].predicted.iloc[0] for key,label in picks]
        cells.append(vals);correct.append([v==truth[pid] for v in vals])
    fig,ax=plt.subplots(figsize=(11.4,5.2));ax.imshow(np.array(correct,int),cmap=matplotlib.colors.ListedColormap(['#efc8c7','#c7e3d3']),vmin=0,vmax=1,aspect='auto')
    for i in range(8):
        for j in range(len(picks)):ax.text(j,i,cells[i][j],ha='center',va='center',fontsize=12)
    ax.set_xticks(range(len(picks)),[label.replace('の特徴量','').replace('過去の補正なし','補正なし') for key,label in picks],rotation=25,ha='right',fontsize=9)
    ax.set_yticks(range(8),[pid+'（正解：'+truth[pid]+'）' for pid in ids]);ax.tick_params(length=0)
    ax.set_title('追加8名の個別予測：緑は正解、赤は誤り')
    fig.text(.5,.01,'同じ人を複数方式で比較。結果を見て人ごとに方式を選ぶ運用ルールではない。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1));save(fig,'図4_追加8名_個別予測')

    # Compare only repeated seeds present in both studies.
    core=pd.read_csv(OUT/'repeated/metrics.csv');foundation=pd.read_csv(OUT/'foundation_repeated/metrics.csv')
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.8),sharey=True)
    definitions=[('core','lr_mean','参加者平均LR'),('core','bag_kernel','集合カーネル'),
                 ('core','spline_gam','加法スプライン'),('foundation','tabpfn35fast_class','TabPFN-Fast')]
    matched=sorted(set(core.repeat)&set(foundation.repeat))
    for ax,scope,label in zip(axes,['old20','all28'],['旧20名内4分割','全28名内4分割']):
        reference=core[(core.scope==scope)&(core.family=='fusion')&(core.method=='legacy_answer_lr')].set_index('repeat').reindex(matched)
        values=[]
        for source,method,name in definitions:
            table=core if source=='core' else foundation
            zz=table[(table.scope==scope)&(table.family=='fusion')&(table.method==method)].set_index('repeat').reindex(matched)
            values.append(100*(zz.accuracy-reference.accuracy).to_numpy())
        ax.boxplot(values,tick_labels=[x[2] for x in definitions],showfliers=False)
        ax.axhline(0,color='#777',linewidth=1);ax.set_title(label);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('同じ分割の従来統合との差（ポイント）')
    fig.suptitle('分割を変えたとき、改善は維持されるか')
    fig.text(.5,.01,f'共通seedの{len(matched)}反復。通常手法の条件選択は各学習側LOPOで再実行。基盤モデルの仕様は固定。\n'
             '同じ被験者の再利用。箱は分割によるばらつきで、未知被験者の信頼区間ではない。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.94));save(fig,'図5_反復分割_従来統合との差')

    q=pd.read_csv(OUT/'answer_target/metrics.csv');fig,axes=plt.subplots(1,2,figsize=(10.5,4.8))
    for ax,scope,title in zip(axes,['all28_LOPO','old20_to_new8'],['28名の168回答','追加8名の48回答']):
        for j,method in enumerate(['fixed_lr','nested_lr','tabpfn35fast_class']):
            vals=[]
            for fam in ['difficulty','semantic','semantic_audio']:
                r=q[(q.scope==scope)&(q.family==fam)&(q.method==method)].iloc[0];vals.append(r.accuracy*100)
            ax.bar(np.arange(3)+(j-1)*.23,vals,width=.23,label=['固定LR','調整込みLR','TabPFN-Fast'][j])
        ax.set_xticks(range(3),['設問ID＋\n文章・語彙難易度','設問ID＋\n意味特徴','同じ意味特徴\n＋音声3特徴']);ax.set_ylim(0,100)
        ax.set_title(title);ax.set_ylabel('AI暫定ラベルとの一致率（%）');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[1].legend(loc='upper left',fontsize=9)
    fig.suptitle('補助評価Q：回答内容の暫定AIラベル（被験者クラスPではない）')
    fig.text(.5,.01,'評価者の全回答を除外。AIラベルの人間による独立確認は未完了。48回答は48人ではない。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.94));save(fig,'図6_回答内容Q_補助比較')
    print('Requested figures generated as PNG/PDF/SVG',flush=True)


if __name__=='__main__':main()
