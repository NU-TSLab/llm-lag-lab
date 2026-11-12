"""Read existing results only. Generate traceable review tables and seven figures."""
from pathlib import Path
import os,json,hashlib
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(OUT/'runtime_cache/matplotlib')
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none',
                     'axes.spines.top':False,'axes.spines.right':False})

SOURCES={
 '探索報告':'20261029/six_step_diagnostics/研究進捗報告_総括.md',
 '探索条件報告':'20261029/six_step_diagnostics/01_設定組合せと近傍検証.md',
 '全探索条件':'20261029/six_step_diagnostics/01_parameter_metrics.csv',
 '特徴測定置換':'20261029/six_step_diagnostics/02_feature_swap_metrics.csv',
 '群別LOPO':'20261029/cohort_separate_lopo/群別LOPO_検証報告.md',
 '群別相関':'20261029/cohort_feature_comparison/21特徴_相関上位10比較.md',
 '基準補正報告':'20261103/four_stage_verification/①_基準音声補正_報告.md',
 '基準補正結果':'20261103/four_stage_verification/01_metrics.csv',
 '4段階報告':'20261103/four_stage_verification/総括_実施内容と結果.md',
 '分離検証':'20261103/separation_validation/意図別検証_要約.md',
 '文献手法報告':'20261105/literature_methods_validation/実施結果_総括.md',
 '切替報告':'20261105/selective_audio_gate/音声切替_検証報告.md',
 '切替結果':'20261105/selective_audio_gate/participant_metrics.csv',
 '混合分割':'20261105/question_mixed_holdout/検証報告.md',
 '聴取準備':'20261107/vad_listening_audit/自動解析と監査設計の報告.md',
 '聴取結果':'20261109/listening_audit_revision_review/修正版の確認結果.md',
 '検出方式報告':'20261109/fixed_vad_classification_comparison/検証結果_目的と方法と考察.md',
 '検出方式分類':'20261109/fixed_vad_classification_comparison/classification_metrics.csv',
 '検出一致':'20261109/fixed_vad_classification_comparison/human_audit_metrics.csv',
 '改善悪化報告':'20261109/audio_gain_mechanism_audit/音声追加の改善悪化_根拠付き検証報告.md',
 '改善悪化個人':'20261109/audio_gain_mechanism_audit/participant_explanations.csv',
 '指標適用報告':'20261109/indicator_scope_validation/報告_目的手法結果考察.md',
 '指標適用結果':'20261109/indicator_scope_validation/metrics.csv',
 '回答採点報告':'20261109/answer_label_independent_trial/outputs/run_ucqyxsb4/結果報告.md',
 '2時間報告':'20261109/two_hour_research_audit/研究検証_全体報告.md',
 '筆記口頭対応':'20261109/two_hour_research_audit/target_alignment/correlations.csv',
 '原音品質':'20261109/two_hour_research_audit/raw_quality/summary.csv',
 '採点一致':'20261109/two_hour_research_audit/labels/agreement_with_prior_ai.csv',
 '集約追加報告':'20261109/one_hour_followup/追加1時間_検証報告.md',
 '集約段階結果':'20261109/one_hour_followup/trace/stage_metrics.csv',
 '最新手法報告':'20261112/estimation_method_study/推定方法検討_総合報告.md',
 '最新文献':'20261112/estimation_method_study/文献調査と採否.md',
 '最新比較結果':'20261112/estimation_method_study/comparisons/all_metrics.csv',
 '最新反復結果':'20261112/estimation_method_study/comparisons/repeated_matched_summary.csv',
 '回答意味比較':'20261112/estimation_method_study/answer_target/metrics.csv',
 '同一C比較':'20261112/estimation_method_study/answer_target/matched_config_metrics.csv',
 'RAG口調':'20261103/tone_vocab_improvement/口調と専門語彙の改善実験報告.md',
 '交通問題改訂':'20261106/question_revision/README.md',
}


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def path(name):
    target=OUT/name;target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise FileExistsError(target)
    return target


def csv(name,rows):
    with path(name).open('x',encoding='utf-8-sig',newline='') as f:pd.DataFrame(rows).to_csv(f,index=False)


def read(name):return pd.read_csv(ROOT/SOURCES[name])


def one(frame,**where):
    z=frame
    for k,v in where.items():z=z[z[k]==v]
    assert len(z)==1,(where,len(z))
    return z.iloc[0]


def save(fig,name,note):
    fig.text(.5,.015,note,ha='center',va='bottom',fontsize=9)
    fig.tight_layout(rect=(0,.075,1,.94))
    for ext in ['png','pdf','svg']:fig.savefig(path(f'figures/{name}.{ext}'),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def main():
    before={name:sha(ROOT/file) for name,file in SOURCES.items()}
    m=read('最新比較結果')
    refs=[('テキストのみ','main:legacy_answer_lr:text:fixed'),('音声のみ','main:legacy_answer_lr:audio:fixed'),
          ('テキスト＋音声','main:legacy_answer_lr:fusion:fixed')]
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.9))
    for ax,scope,title in zip(axes,['all28_LOPO','old20_to_new8'],['全28名LOPO：27名で学習→1名を推定','旧20名で学習→追加8名を推定']):
        for j,(label,v) in enumerate(refs):
            r=one(m,scope=scope,variant=v);rows.append(dict(scope=scope,method=label,correct=int(r.correct),n=int(r.n),accuracy=r.accuracy))
            ax.bar(j,100*r.accuracy,color=['#9caab1','#75b2bc','#1d6388'][j],width=.6)
            ax.text(j,100*r.accuracy+2,f'{int(r.correct)}/{int(r.n)}名\n{100*r.accuracy:.1f}%',ha='center',fontsize=11)
        ax.set_xticks(range(3),[x[0].replace('＋','＋\n') for x in refs]);ax.set_ylim(0,110);ax.set_yticks([0,25,50,75,100]);ax.set_title(title,fontsize=11)
        ax.set_ylabel('被験者クラスPのAccuracy（%）');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('図1　音声の効果は、学習に含める被験者によって異なる',fontsize=15)
    save(fig,'図1_評価条件別_3モデル比較','正解P：筆記得点由来。各人6回答を同じ側に分離。\n追加8名は低5・中3・高0で既に探索済み。独立した最終評価ではない。')
    csv('data/図1_評価条件別_3モデル比較.csv',rows)

    swaps=read('特徴測定置換');grid=read('全探索条件')
    neigh=grid[(grid.family=='neighborhood')&(grid.evaluation=='all28_LOPO')&(grid['mode']=='fusion')]
    assert len(neigh)==243 and int((neigh.correct==23).sum())==5
    rows=[];fig,axes=plt.subplots(1,2,figsize=(11.2,4.9))
    names=['従来測定','連続発話時間\nだけ更新','さらに\n発声待ちも更新','3特徴の\n測定を更新']
    for i,(key,label) in enumerate(zip(['features_000','features_010','features_110','features_111'],names)):
        r=one(swaps,condition=key,evaluation='all28_LOPO',mode='fusion');rows.append(dict(condition=key,label=label.replace('\n',''),correct=int(r.correct),n=28))
        axes[0].bar(i,r.correct,color='#2d819c',width=.6);axes[0].text(i,r.correct+.5,f'{int(r.correct)}/28',ha='center')
    axes[0].set_xticks(range(4),names,fontsize=10);axes[0].set_ylim(0,28);axes[0].set_ylabel('正解人数（名）');axes[0].set_title('同じ3特徴を残し、測定値を順に変更')
    freq=neigh.correct.value_counts().sort_index();axes[1].bar(freq.index,freq.values,color=['#9dbbc7' if v<23 else '#dc9565' for v in freq.index])
    for k,v in freq.items():axes[1].text(k,v+1,str(v),ha='center')
    axes[1].set_xticks(freq.index);axes[1].set_ylim(0,max(freq.values)+10);axes[1].set_xlabel('28名中の正解人数（名）');axes[1].set_ylabel('該当した設定数')
    axes[1].set_title('近い243設定の分布：最高23名は5設定だけ')
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('図2　82.1%は測定の組合せに依存し、近い設定でも一定ではない',fontsize=14)
    save(fig,'図2_最高値の成立と設定依存','10/29の保存結果。左は回答・基準の両方を同時に再測定。\n右の中央値は20/28名（71.4%）。設定は同じデータで探索済み。')
    csv('data/図2_測定変更の寄与.csv',rows);csv('data/図2_近傍243条件.csv',neigh)
    csv('data/補足_2択5項目の32条件.csv',grid[(grid.family=='factorial')&(grid.evaluation=='all28_LOPO')&(grid['mode']=='fusion')])

    bm=read('基準補正結果');fig,ax=plt.subplots(figsize=(8.5,5.1));rows=[]
    names=[('full_raw','補正なし'),('full_difference','基準全体との差'),('full_relative','基準全体への相対差'),
           ('first10_relative','基準の先頭10秒への相対差'),('middle10_relative','基準の中央10秒への相対差'),('last10_relative','基準の末尾10秒への相対差')]
    for i,(key,label) in enumerate(names):
        r=one(bm,condition=key,scope='old20_to_new8');rows.append(dict(condition=key,label=label,correct=int(r.correct),n=8))
        ax.barh(i,r.correct,color='#d6a36e' if i==0 else '#74aabc');ax.text(r.correct+.12,i,f'{int(r.correct)}/8名',va='center')
    ax.set_yticks(range(6),[x[1] for x in names]);ax.invert_yaxis();ax.set_xlim(0,8.7);ax.set_xticks(range(9));ax.set_xlabel('追加8名の正解人数（名）')
    ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('図3　基準音声補正は、常に精度を上げるわけではない',fontsize=14)
    save(fig,'図3_基準音声補正_1特徴の比較','11/3。平均連続発話時間1特徴＋LR、6回答の特徴を先に平均、質問補正なし。\n3音声特徴＋テキストの82.1%方式とは別実験。追加8名は探索済み。')
    csv('data/図3_基準音声補正.csv',rows)

    audit=read('検出一致');cl=read('検出方式分類');fig,axes=plt.subplots(1,2,figsize=(10.4,4.9));rows=[]
    for i,(key,label) in enumerate([('energy_current','現行Energy'),('rvad_native','rVADfast')]):
        a=one(audit,condition=key,selection='random_stratum_weighted_complete24',boundary_scope='all_frames')
        b=one(cl,condition=key,evaluation='all28_LOPO',mode='fusion');rows.append(dict(condition=key,n_audit_intervals=int(a.n_items),speech_detection_f1=a.f1,class_correct=int(b.correct),n_people=28,class_accuracy=b.accuracy))
        axes[0].bar(i,a.f1,color=['#75aaba','#de9a6e'][i],width=.55);axes[0].text(i,a.f1+.02,f'{a.f1:.3f}',ha='center')
        axes[1].bar(i,100*b.accuracy,color=['#75aaba','#de9a6e'][i],width=.55);axes[1].text(i,100*b.accuracy+2,f'{int(b.correct)}/28名\n{100*b.accuracy:.1f}%',ha='center')
    axes[0].set_ylim(0,1.08);axes[0].set_ylabel('発話検出F1（0～1）');axes[0].set_title('人の参照区間との一致：向上')
    axes[1].set_ylim(0,110);axes[1].set_ylabel('理解度分類のAccuracy（%）');axes[1].set_title('同じ3特徴・分類手順：低下')
    for ax in axes:ax.set_xticks([0,1],['現行Energy','rVADfast']);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('図4　発話検出の改善と、理解度分類の改善は同じではない',fontsize=14)
    save(fig,'図4_発話検出と理解度分類','11/9。左は無作為24区間の層別重み付き推定、右は28名LOPO。\n両方式で回答・基準を処理し、同じ設定のLRを学習し直した。測定のF1と分類Accuracyは別指標。')
    csv('data/図4_発話検出と分類.csv',rows)

    gate=read('切替結果');activity=read('指標適用結果');stages=read('集約段階結果')
    definitions=[('従来テキスト','latest','main:legacy_answer_lr:text:fixed'),('従来統合','latest','main:legacy_answer_lr:fusion:fixed'),
        ('発話活動量を追加','activity','add_activity_log|weighted'),('回答重みを最大1/3','activity','current|cap_033'),
        ('音声利用を選択的に切替','gate','selective_participant'),('6回答の特徴を先に平均','stage','E_train_person_mean_person_scale'),
        ('集合カーネル','latest','main:bag_kernel:fusion:nested'),('TabPFN-3.5-Fast','latest','foundation:tabpfn35fast_class:fusion'),
        ('従来統合＋WavLM','latest','ssl:lr_mean:fusion_wavlm_diff3:nested'),('過去の補正なし1特徴LR','latest','controls:lr_person_weight1:raw_run')]
    fig,axes=plt.subplots(1,2,figsize=(11.7,6.9),sharey=True);rows=[]
    for ax,scope,title in zip(axes,['all28_LOPO','old20_to_new8'],['全28名LOPO','旧20名→追加8名']):
        for i,(label,kind,key) in enumerate(definitions):
            if kind=='latest':r=one(m,scope=scope,variant=key)
            elif kind=='activity':r=one(activity,evaluation=scope,method=key,mode='fusion')
            elif kind=='gate':r=one(gate,scope=scope,method=key)
            else:r=one(stages,scope=scope,stage=key)
            rows.append(dict(label=label,scope=scope,source=kind,condition=key,correct=int(r.correct),n=int(r.n),accuracy=r.accuracy))
            ax.barh(i,100*r.accuracy,color='#225f80' if i==1 else '#dda36e' if i==9 else '#8bb7c6')
            ax.text(100*r.accuracy+1,i,f'{int(r.correct)}/{int(r.n)}',va='center',fontsize=10)
        ax.set_xlim(0,105);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('Accuracy（%）');ax.set_title(title);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(definitions)),[x[0] for x in definitions]);axes[0].invert_yaxis()
    fig.suptitle('図5　改良は一部で有効だが、両方の評価で一貫して優れる方式は未確立',fontsize=14)
    save(fig,'図5_改良方法と最新モデルの比較','被験者クラスP、各人6回答を分離。各方式の入力・条件選択・学習単位は本文に明記。\n複数変更を含む方式全体の比較であり、各処理の単独効果ではない。追加8名は既に探索済み。')
    csv('data/図5_改良方法の比較.csv',rows)

    q=read('回答意味比較');matched=read('同一C比較');rows=[];fig,axes=plt.subplots(1,3,figsize=(11.2,4.8),sharey=True)
    panels=[('同じC=0.03','matched',2),('学習側で別々のCを選択','nested',None),('同じC=1（事後診断）','matched',6)]
    for ax,(title,kind,config) in zip(axes,panels):
        for i,(family,label) in enumerate([('semantic','意味のみ'),('semantic_audio','意味＋音声')]):
            if kind=='matched':r=one(matched,family=family,config=config);C=float(r.C)
            else:r=one(q,scope='old20_to_new8',family=family,method='nested_lr');C=.03 if i==0 else 1.
            rows.append(dict(panel=title,family=family,C=C,correct=int(r.correct),n=48))
            ax.bar(i,r.correct,color=['#879dab','#3d879c'][i],width=.58);ax.text(i,r.correct+1,f'{int(r.correct)}/48\nC={C:g}',ha='center',fontsize=10)
        ax.set_title(title,fontsize=11);ax.set_xticks([0,1],['意味のみ','意味＋音声']);ax.set_ylim(0,49);ax.set_yticks([0,12,24,36,48]);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel('暫定AI内容ラベルQと一致した回答数')
    fig.suptitle('図6　36→38回答を、そのまま音声の効果とは説明できない',fontsize=14)
    save(fig,'図6_音声追加と正則化の切り分け','11/12。旧20名学習→追加8名48回答。設問IDを共通入力、class_weight=balanced。\nQは人間未確認のAI採点。C=1の39件は追加群を見た診断値で、独立した最終精度ではない。')
    csv('data/図6_正則化をそろえた比較.csv',rows)

    timeline=[('10/29','最高値82.1%が、何に依存するか',
        '測定5項目の32組合せ・近傍243条件を比較 → 設定と学習群への依存を確認'),
        ('11/3','個人差補正・条件選択・回答集約が原因か',
        '基準音声の区間、補正、LOPO内選択を比較 → 補正・選択の不安定さを確認'),
        ('11/5','融合方法・新特徴・分類器で解決できるか',
        '確率切替、ポーズ位置、リズム、TabICLv2 → 追加8名で安定した上乗せなし'),
        ('11/7～9','音声を正しく測れば改善するか',
        '3種VAD＋48区間の聴取監査 → 測定一致の向上と理解度分類の低下が両立'),
        ('11/9','音声が何を捉え、何を誤るのか',
        '特徴寄与・暫定回答採点・活動量・集約分解 → 短い無回答と目標のずれを特定'),
        ('11/12','最新モデル・意味特徴・音声埋め込みは有効か',
        'TabPFN、集合カーネル、E5、WavLM、反復検証 → 従来法の安定した更新なし')]
    fig,ax=plt.subplots(figsize=(11.2,8.6));ax.set_axis_off()
    for i,(date,goal,result) in enumerate(timeline):
        y=.91-i*.145
        ax.add_patch(FancyBboxPatch((.02,y-.042),.13,.085,boxstyle='round,pad=.01',fc='#2c6d8b',ec='none'))
        ax.text(.085,y,date,color='white',ha='center',va='center',fontsize=12)
        ax.add_patch(FancyBboxPatch((.19,y-.051),.78,.102,boxstyle='round,pad=.013',fc='#edf3f6',ec='#a9c3cf'))
        ax.text(.215,y+.019,goal,va='center',fontsize=12,weight='bold');ax.text(.215,y-.022,result,va='center',fontsize=10)
        if i<5:ax.annotate('',xy=(.085,y-.092),xytext=(.085,y-.056),arrowprops=dict(arrowstyle='->',color='#7395a5',lw=1.7))
    fig.suptitle('図7　この約2週間で、精度の追求から「成立条件と限界の解明」へ進んだ',fontsize=14)
    save(fig,'図7_2週間の研究の流れ','対象期間：2026/10/29～11/12。日付は保存先・報告記録に基づく。\n同じ28名を用いた探索と診断であり、新規参加者による独立確認が増えたという意味ではない。')
    csv('data/時系列一覧.csv',[dict(date=a,purpose=b,result=c) for a,b,c in timeline])
    records=[]
    for alias,file in SOURCES.items():
        after=sha(ROOT/file);assert before[alias]==after,file
        records.append(dict(alias=alias,path=str(ROOT/file),sha256=after,unchanged=True))
    csv('参照元一覧_ハッシュ照合.csv',records)
    with path('validation.json').open('x',encoding='utf-8') as f:json.dump(dict(
        n_sources=len(records),all_sources_unchanged=True,n_figures=7,formats=['PNG300dpi','PDF','SVG'],
        n_primary_people=28,n_primary_answers=168,n_new_people=8,
        numerical_results_read_from_existing_csv=True,new_model_training=False,
        note='Historical summary only. Targets P and provisional Q, distinct configurations and evaluation scopes remain separate.'),f,ensure_ascii=False,indent=2)
    print('Seven figures and source tables created; original sources unchanged:',len(records),flush=True)


if __name__=='__main__':main()
