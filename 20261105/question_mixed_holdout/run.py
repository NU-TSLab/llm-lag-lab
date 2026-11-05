"""Distinct heldout people per question; every answer evaluated exactly once per experiment.
Original data untouched. Two interpretations: pooled vs per-question training.
"""
from pathlib import Path
import os,sys,json,itertools,time
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261029/six_step_diagnostics'))
import analyze as a
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
L=np.array(['低','中','高']);QUESTION=['q'+str(i) for i in range(1,7)]
CONFIGS=[('text',False,False),('audio1',False,False),('fusion1',False,False),('audio3_relative',True,True),('fusion3_relative',True,True)]
NAMES={'text':'テキスト2特徴','audio1':'音声1特徴・補正なし','fusion1':'テキスト＋音声1特徴','audio3_relative':'参考：音声3特徴・補正あり','fusion3_relative':'参考：テキスト＋音声3特徴・補正あり'}
SCHEMES={'participant_LOPO':'従来：被験者6回答を一括除外','mixed_pooled':'設問別に異なる人を除外・全設問で学習','mixed_question_models':'設問別に異なる人を除外・同じ設問のみで学習'}
def save(x,n):pd.DataFrame(x).to_csv(OUT/(n+'.csv'),index=False,encoding='utf-8-sig')
def stats(y,p):
    cm=confusion_matrix(y,p,labels=L)
    return dict(n=len(y),correct=int(np.trace(cm)),accuracy=float(np.trace(cm)/len(y)),macro_f1=float(f1_score(y,p,labels=L,average='macro',zero_division=0)),middle_recall=float(cm[1,1]/cm[1].sum()) if cm[1].sum() else np.nan,cm=json.dumps(cm.tolist()))
def fit(tr,te,config):
    name,relative,center=config;g=a.r.G;x=VALUES[g['aidx']].copy();n=VALUES[g['nidx']]
    assert len(set(tr)&set(te))==0
    if relative:x=(x-n)/(abs(n)+np.maximum(np.median(abs(n[tr]),axis=0)*.1,.001))
    if center:
        for q in QUESTION:
            ix=tr[g['q'][tr]==q]
            # Question-specific training needs no statistics from other questions.
            if len(ix):x[g['q']==q]-=np.median(x[ix],axis=0)
    if name=='text':xx=g['text']
    elif name=='audio1':xx=x[:,[1]]
    elif name=='fusion1':xx=np.c_[g['text'],x[:,[1]]]
    elif name=='audio3_relative':xx=x
    else:xx=np.c_[g['text'],x]
    model=a.m.classifier().fit(xx[tr],g['y'][tr]);pp=model.predict_proba(xx[te]);p=np.zeros((len(te),3))
    for j,label in enumerate(model.classes_):p[:,list(L).index(label)]=pp[:,j]
    return p
def folds(ids,scheme):
    g=a.r.G;population=np.flatnonzero(np.isin(g['who'],ids));lookup={(g['who'][i],g['q'][i]):int(i) for i in population}
    if scheme=='participant_LOPO':
        for k,pid in enumerate(ids):
            te=np.array([lookup[(pid,q)] for q in QUESTION]);yield k,population[~np.isin(population,te)],te
    else:
        order=np.random.default_rng(42).permutation(sorted(ids));n=len(order)
        for k in range(n):
            heldout=[(order[(k+j)%n],q) for j,q in enumerate(QUESTION)]
            assert len({p for p,q in heldout})==6
            te=np.array([lookup[z] for z in heldout]);yield k,population[~np.isin(population,te)],te
def main():
    global VALUES
    t=time.monotonic();a.r.init();g=a.r.G;VALUES,_=a.r.features(a.WIN)
    sourcefiles=[a.r.OUT/'input_snapshot.csv',a.r.OUT/'recording_map.csv',a.r.OUT/'energy_cache.npz',ROOT/'20261019/comprehension_models/model_utils.py']
    hashes={str(p.relative_to(ROOT)):a.m.sha256(p) for p in sourcefiles}
    manifest=pd.read_csv(a.r.OUT/'source_hashes_private.csv')
    assert len(set(g['aidx']))==168 and manifest.iloc[g['aidx']].sha256.nunique()==168
    rows=[];splitrows=[];audit=[]
    for scope,ids in [('old20',g['old']),('all28',g['ids'])]:
        total=6*len(ids);population=np.flatnonzero(np.isin(g['who'],ids))
        for scheme in SCHEMES:
            counts=np.zeros(len(g['d']),int)
            for k,tr,te in folds(ids,scheme):
                counts[te]+=1;assert not set(tr)&set(te)
                assert len(tr)==total-6 and len(te)==6
                for i in te:
                    splitrows.append(dict(scope=scope,scheme=scheme,fold=k+1,participant_id=g['who'][i],question_id=g['q'][i],answer_id=g['who'][i]+'_'+g['q'][i],training_answers=len(tr),overlapping_people=len(set(g['who'][tr])&set(g['who'][te]))))
                for config in CONFIGS:
                    if scheme=='mixed_question_models':
                        p=np.empty((6,3))
                        for j,i in enumerate(te):
                            qq=g['q'][i];qtr=tr[g['q'][tr]==qq]
                            assert len(qtr)==len(ids)-1 and g['who'][i] not in set(g['who'][qtr])
                            p[j]=fit(qtr,np.array([i]),config)[0]
                    else:p=fit(tr,te,config)
                    for i,pp in zip(te,p):rows.append(dict(scope=scope,scheme=scheme,model=config[0],fold=k+1,participant_id=g['who'][i],question_id=g['q'][i],answer_id=g['who'][i]+'_'+g['q'][i],cohort=g['d'].iloc[i].cohort,truth=g['y'][i],predicted=L[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2]))
            assert np.all(counts[population]==1) and counts[population].sum()==total
            audit.append(dict(scope=scope,scheme=scheme,n_answers=total,folds=len(ids),test_usage_min=int(counts[population].min()),test_usage_max=int(counts[population].max()),same_fold_answer_overlap=0,training_reuse_across_folds=True))
            print(scope,scheme,'done',flush=True)
    pred=pd.DataFrame(rows);assert not pred.duplicated(['scope','scheme','model','answer_id']).any()
    save(pred,'answer_predictions');save(splitrows,'heldout_assignments');save(audit,'split_audit')
    metrics=[];pt=[];qmetrics=[];changes=[]
    for (scope,scheme,model),z in pred.groupby(['scope','scheme','model'],sort=False):
        metrics.append(dict(scope=scope,scheme=scheme,model=model,**stats(z.truth,z.predicted)))
        for q,zz in z.groupby('question_id'):qmetrics.append(dict(scope=scope,scheme=scheme,model=model,question_id=q,**stats(zz.truth,zz.predicted)))
        for pid,zz in z.groupby('participant_id'):
            assert len(zz)==6 and zz.question_id.nunique()==6
            for aggregate in ['mean','weighted']:
                pp=zz[['p_low','p_mid','p_high']].to_numpy();p=pp.mean(0) if aggregate=='mean' else a.m.aggregate(pp)
                pt.append(dict(scope=scope,scheme=scheme,model=model,aggregation=aggregate,participant_id=pid,truth=zz.truth.iloc[0],predicted=L[p.argmax()],p_low=p[0],p_mid=p[1],p_high=p[2]))
    pt=pd.DataFrame(pt);pm=[]
    for (scope,scheme,model,agg),z in pt.groupby(['scope','scheme','model','aggregation'],sort=False):pm.append(dict(scope=scope,scheme=scheme,model=model,aggregation=agg,**stats(z.truth,z.predicted)))
    for scope,model in itertools.product(['old20','all28'],[z[0] for z in CONFIGS]):
        z=pred[(pred.scope==scope)&(pred.model==model)];base=z[z.scheme=='participant_LOPO'].set_index('answer_id')
        for scheme in ['mixed_pooled','mixed_question_models']:
            alt=z[z.scheme==scheme].set_index('answer_id').reindex(base.index)
            for aid in base.index:
                aa=base.loc[aid];bb=alt.loc[aid];delta=int(bb.predicted==bb.truth)-int(aa.predicted==aa.truth)
                changes.append(dict(scope=scope,model=model,alternative=scheme,answer_id=aid,participant_id=aa.participant_id,question_id=aa.question_id,truth=aa.truth,before=aa.predicted,after=bb.predicted,change=delta))
    save(metrics,'answer_metrics');save(qmetrics,'question_metrics');save(pt,'participant_predictions');save(pm,'participant_metrics');save(changes,'answer_changes')
    assignment=pd.DataFrame(splitrows)
    for scope in ['old20','all28']:
        assignment[(assignment.scope==scope)&(assignment.scheme=='mixed_pooled')].pivot(index='fold',columns='question_id',values='participant_id').to_csv(OUT/(scope+'_fold_table.csv'),encoding='utf-8-sig')
    assert all(a.m.sha256(ROOT/p)==h for p,h in hashes.items())
    protocol=dict(seed=42,rule='Shuffle participant IDs once with seed42; qj at fold k holds perm[(k+j)%N]; j=0..5. No score/label use in assignment.',scopes=['old20','all28'],models=CONFIGS,vad=a.WIN,classifier='median imputer + RobustScaler + balanced L2 logistic regression C=.1 max_iter3000 seed42; all fitted on train only',label='participant score-based low/mid/high copied to each answer, not answer-content correctness',test_usage='each answer exactly once per scope/scheme/model; no train/test answer intersection in any fold',train_usage='training rows are reused across folds, as in ordinary cross-validation; across experiments the same corpus is compared deliberately',answer_recording_indices_unique=168,answer_content_hashes_unique=168,question_model_equivalence='same-question-only predictions are identical to leave-one-participant-out within each question; offset changes grouping/scheduling only',warning='mixed_pooled shares participants and baseline recordings between training and test; not unseen-participant LOPO. All data previously explored.',sources_sha256=hashes,source_files_unchanged=True,seconds=time.monotonic()-t)
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2));report(pd.DataFrame(metrics),pd.DataFrame(pm),pd.DataFrame(changes),assignment)
    print(pd.DataFrame(metrics).to_string(index=False));print('done',time.monotonic()-t,flush=True)
def report(m,pm,changes,assignment):
    lines=['# 設問ごとに異なる被験者を外す交差検証','', '## 何を実施したか','',
      '旧20名120回答と全28名168回答を対象に、q1～q6の評価者をそれぞれ異なる人にした。被験者IDをseed42で一度並べ替え、評価回kのqjには順番(k+j) mod Nの人を配置する巡回割当を使用。得点・ラベル・予測精度を見て割当は選んでいない。各回6人は全員異なり、各設問について全員が1回ずつ評価される。',
      '3方式を比較した。①従来LOPO：同じ1人の6回答を外し、残りの全回答で学習。②設問別異人・全設問学習：q1～q6で異なる人の計6回答を外し、残り114/162回答で学習。③設問別異人・同設問学習：各設問について、残り19/27人のその設問の回答だけで別モデルを学習。',
      '①②は学習114/162回答、評価6回答で数を一致。②は評価対象者の別の5回答と同じ基準音声由来の特徴が学習側に入る。回答そのものの重複はないが、人物情報の共有があり、未知被験者向けLOPOではない。③は同じ設問のモデルに対象者の回答が入らず、設問別LOPOに相当する。',
      '「同じデータを2度使わない」は各実験内で各回答の評価回数を必ず1回にし、同じ回の学習・評価に同じ回答を入れないこととして実装した。通常の交差検証と同様、学習回答は別の回で再利用する。旧20名と全28名・各方式・各モデル間で同じデータを比較に使うことも意図的であり、別の独立データとして扱わない。',
      '正解は現在の被験者単位の理解度ラベルを各回答へ付けたもの。回答内容そのものの正誤・理解度の正解ラベルではない。主結果は回答単位の一致率である。',
      '', '## 固定したモデルと前処理','',
      '中央値補完→RobustScaler→balanced L2多クラスロジスティック回帰（C=.1、max_iter3000、seed42）。補完・尺度変換・相対差の安定化定数・質問中央値は各回の学習回答のみから計算。モデル・音声検出・特徴の再探索は行っていない。',
      '主比較：テキスト2特徴、平均連続発話時間1特徴（補正なし）、両者の3特徴統合。参考比較：従来音声3特徴とテキスト＋音声3特徴（基準音声相対差・質問中央値補正あり）。参考と主比較の差を特徴数だけの効果としない。',
      'VADは過去の候補設定alpha=.425、cap25dB、shift+1dB、結合.20秒、最小活動長.08秒。息と発声を新たに聴取確認した測定仕様ではない。元音声・既存コード・採点は変更していない。外部送信なし。','',
      '## 回答ごとの結果','']
    for scope in ['old20','all28']:
        lines+=['### '+('旧20名・120回答' if scope=='old20' else '全28名・168回答'),'','|モデル|従来LOPO|異人・全設問学習|異人・同設問学習|','|---|---:|---:|---:|']
        for model in NAMES:
            cells=[]
            for scheme in SCHEMES:
                row=m[(m.scope==scope)&(m.scheme==scheme)&(m.model==model)].iloc[0];cells.append(f'{row.accuracy:.1%}（{row.correct}/{row.n}）')
            lines.append('|'+NAMES[model]+'|'+'|'.join(cells)+'|')
    lines+=['','## 従来LOPOからの正誤変化','', '|群|モデル|比較先|改善回答数|悪化回答数|','|---|---|---|---:|---:|']
    for (scope,model,scheme),z in changes.groupby(['scope','model','alternative'],sort=False):lines.append(f'|{scope}|{NAMES[model]}|{SCHEMES[scheme]}|{int((z.change>0).sum())}|{int((z.change<0).sum())}|')
    lines+=['','## 被験者単位の参考集約','',
      '同じ評価回の6回答は異なる人なので、まとめて1人のラベルを出さない。各回答を1回ずつ評価した予測を元の被験者へ戻し、その人の6確率を集約した参考結果もparticipant_metrics.csvへ保存した。混合分割では各回答が異なるモデルの出力で、本人の他回答が学習に含まれるため、新規被験者へ一括適用する精度ではない。',
      '', '|群・モデル（確率加重平均）|従来LOPO|異人・全設問学習|異人・同設問学習|','|---|---:|---:|---:|']
    for scope,model in itertools.product(['old20','all28'],['audio1','fusion3_relative']):
        cells=[]
        for scheme in SCHEMES:
            row=pm[(pm.scope==scope)&(pm.scheme==scheme)&(pm.model==model)&(pm.aggregation=='weighted')].iloc[0];cells.append(f'{row.accuracy:.1%}（{row.correct}/{row.n}）')
        lines.append('|'+scope+'／'+NAMES[model]+'|'+'|'.join(cells)+'|')
    lines += [
      '', '## 解釈','',
      '②で改善しても、同じ人の別回答を使えること、学習人物の構成、前処理値の変化などが同時に変わるため、純粋な話者暗記効果の証明ではない。改善しなくても人物混在が安全という証明にはならない。',
      '③は各設問で全員を1回ずつ外すため、設問ごとの通常のLOPOと同じ学習・評価の組合せになる。設問間でどの人の評価を同じ回に並べるかを変えても、設問モデルが独立なら個々の予測は変わらない。',
      '③の学習数は各モデル19/27回答で①②の114/162回答より少ない。③の低下を、設問別学習が本質的に不適切だという証拠にはしない。今回の割当は固定seed42の1通りであり、すべてのばらつかせ方に同じ結果を保証しない。',
      '過去の条件・特徴選択では28名の結果を見ている。今回の分割を変えても独立した未知データ評価には戻らない。回答別の内容ラベルで評価した精度でもない。',
      '', '## 出力・再実行','',
      '- old20_fold_table.csv / all28_fold_table.csv：各回で外す6名の一覧。heldout_assignments.csv：全割当。split_audit.csv：評価が1回答1回、同一回の回答重複0の検査。',
      '- answer_predictions.csv / answer_metrics.csv / question_metrics.csv：回答別予測・成績・設問別成績。answer_changes.csv：改善・悪化した回答。',
      '- participant_predictions.csv / participant_metrics.csv：元の被験者へ戻した参考集約。',
      '- `./rakuten-env/bin/python 20261105/question_mixed_holdout/run.py`。既存rakuten-envのnumpy,pandas,scipy,scikit-learn,librosa,matplotlibを使用。',
      '- 既存ファイルの編集なし。設定・入力ハッシュ・重複チェックの説明はprotocol.json。']
    (OUT/'検証報告.md').write_text('\n'.join(lines)+'\n')
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';fontManager.addfont(font);plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':10,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,2,figsize=(11,5));colors=['#386fa4','#d98b35','#4d9977']
    for ax,scope in zip(axs,['old20','all28']):
        for k,scheme in enumerate(SCHEMES):
            z=m[(m.scope==scope)&(m.scheme==scheme)].set_index('model').loc[list(NAMES)]
            bars=ax.bar(np.arange(5)+(k-1)*.25,z.accuracy*100,.25,color=colors[k],label=['従来LOPO','異人・全設問学習','異人・同設問学習'][k]);ax.bar_label(bars,fmt='%.1f',fontsize=7,padding=2)
        ax.set_xticks(range(5),['テキスト','音声1','統合1','音声3\n補正あり','統合3\n補正あり']);ax.set_ylim(0,100);ax.set_ylabel('回答単位の一致率（%）');ax.set_title('旧20名・120回答' if scope=='old20' else '全28名・168回答');ax.legend(fontsize=8)
    fig.suptitle('設問ごとに異なる被験者を評価用に残した比較');fig.text(.5,.015,'各回答は各実験で1回だけ評価。正解は被験者ラベル。異人・全設問学習では同じ人の別回答が学習に入る。',ha='center',fontsize=9);fig.tight_layout(rect=[0,.06,1,.95])
    for ext in ['png','pdf']:fig.savefig(OUT/('分割方法別_回答単位精度.'+ext),dpi=250,bbox_inches='tight')
    plt.close(fig)
if __name__=='__main__':main()
