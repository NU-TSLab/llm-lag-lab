"""New answer-content labels and grouped evaluation. All writes exclusive and under NEW folder.
Run with python -B; original files, original labels and saved models are never modified.
"""
from pathlib import Path
import os,sys
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,hashlib,tempfile,importlib.util
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,f1_score
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
assert OUT==ROOT/'20261109/answer_label_independent_trial'
spec=importlib.util.spec_from_file_location('readonly_legacy_answer_trial',ROOT/'20261029/six_step_diagnostics/analyze.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
LABELS=['低','中','高']; MODES=['text','audio','fusion']

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def safe_path(dest,name):
    path=(dest/name).resolve();path.relative_to(OUT)
    assert not path.exists(),f'Overwrite prohibited: {path}'
    return path
def csv_new(dest,name,data):
    with safe_path(dest,name).open('x',encoding='utf-8-sig',newline='') as f:pd.DataFrame(data).to_csv(f,index=False)
def json_new(dest,name,data):
    with safe_path(dest,name).open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2)
def md_new(dest,name,text):
    with safe_path(dest,name).open('x',encoding='utf-8') as f:f.write(text)
def metrics(y,p):
    cm=confusion_matrix(y,p,labels=LABELS);n=len(y)
    return dict(n_answers=n,correct=int(np.trace(cm)),accuracy=float(np.trace(cm)/n),
        macro_f1=float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),
        recall_low=float(cm[0,0]/cm[0].sum()) if cm[0].sum() else None,
        recall_mid=float(cm[1,1]/cm[1].sum()) if cm[1].sum() else None,
        recall_high=float(cm[2,2]/cm[2].sum()) if cm[2].sum() else None,cm=json.dumps(cm.tolist()))

def main():
    # Every run gets a new output directory. No overwrite even of this trial's past outputs.
    outputs=OUT/'outputs';outputs.mkdir(exist_ok=True)
    dest=Path(tempfile.mkdtemp(prefix='run_',dir=outputs))
    judgments_path=OUT/'new_judgments.json';rubric=OUT/'採点基準.md'
    sources=pd.read_csv(ROOT/'20261028/extended_vad_search/source_hashes_private.csv')
    idpath=ROOT/'20261022/onset_fluency_validation/private/id_map.json'
    reverse={v:k for k,v in json.loads(idpath.read_text()).items()}
    raw=json.loads(judgments_path.read_text());labelrows=[];textpaths=[]
    for q,items in raw.items():
        assert len(items)==28 and len({x[0] for x in items})==28
        for pid,label,reason,review in items:
            assert label in LABELS and reason
            path=ROOT/'20261019/comprehension_models/transcriptions/session1/text'/f'{reverse[pid]}_{q}.txt'
            if not path.exists():path=ROOT/'audio_inputs'/f'{reverse[pid]}_{q}.txt'
            assert path.is_file();textpaths.append(path)
            labelrows.append(dict(participant_id=pid,question_id=q,answer_label=label,answer_score=LABELS.index(label),
                grading_reason=reason,review_required=review,transcript_original=path.read_text(encoding='utf-8-sig').strip(),
                transcript_sha256=sha(path),judge='Codexによる今回のAI暫定内容採点。人間確定ではない。'))
    labels=pd.DataFrame(labelrows).sort_values(['participant_id','question_id']).reset_index(drop=True)
    assert len(labels)==168 and labels.groupby('participant_id').size().eq(6).all()
    # Fingerprints include old labels only to verify preservation, not to grade or train.
    protected=[Path(p) for p in sources.path]+textpaths+[idpath,judgments_path,rubric,ROOT/'1_reading_material (1).pdf',ROOT/'問題文.txt',
        ROOT/'score.csv',ROOT/'20261019/comprehension_models/input_audio/score.csv',
        ROOT/'20261023/oral_answer_content_audit/content_ratings_168.csv',
        ROOT/'20261028/extended_vad_search/input_snapshot.csv',ROOT/'20261028/extended_vad_search/recording_map.csv',
        ROOT/'20261028/extended_vad_search/energy_cache.npz',ROOT/'20261029/six_step_diagnostics/analyze.py',
        ROOT/'20261028/extended_vad_search/run.py',ROOT/'20261019/comprehension_models/model_utils.py',
        ROOT/'20261109/fixed_vad_classification_comparison/answer_probabilities.csv']
    protected=sorted(set(p.resolve() for p in protected if p.exists()))
    before={str(p):sha(p) for p in protected}
    a.r.init();G=a.r.G;v,_=a.r.features(a.WIN)
    d=G['d'][['participant_id','question_id','cohort']].copy().merge(labels,on=['participant_id','question_id'],validate='one_to_one',sort=False)
    assert d.participant_id.tolist()==list(G['who']) and d.question_id.tolist()==list(G['q'])
    y=d.answer_label.to_numpy();assert all(y[i]==labels.set_index(['participant_id','question_id']).loc[(p,q),'answer_label'] for i,(p,q) in enumerate(zip(G['who'],G['q'])))
    csv_new(dest,'新規_回答内容ラベル168.csv',d)
    dist=d.groupby(['question_id','answer_label']).size().unstack(fill_value=0).reindex(columns=LABELS,fill_value=0)
    csv_new(dest,'label_distribution_by_question.csv',dist.reset_index())
    predictions=[];folds=[]
    for fold,(ev,tr,te,groups) in enumerate(G['folds']):
        assert not set(G['who'][tr])&set(G['who'][te])
        x=a.r.prep(v,tr)
        inputs={'text':G['text'],'audio':x,'fusion':np.c_[G['text'],x]}
        for mode,xx in inputs.items():
            model=a.m.classifier().fit(xx[tr],y[tr]);prob=a.m.probabilities(model,xx[te])
            assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1)
            for i,p in zip(te,prob):
                predictions.append(dict(evaluation_type='answer_label_retrained',evaluation=ev,mode=mode,
                    participant_id=G['who'][i],question_id=G['q'][i],cohort=d.iloc[i].cohort,
                    truth=y[i],predicted=LABELS[p.argmax()],p_low=p[0],p_mid=p[1],p_high=p[2],review_required=bool(d.iloc[i].review_required)))
            folds.append(dict(evaluation=ev,fold=fold,mode=mode,train_people=';'.join(sorted(set(G['who'][tr]))),
                test_people=';'.join(sorted(set(G['who'][te]))),n_train_answers=len(tr),n_test_answers=len(te),
                training_labels='new_answer_content_labels',participant_disjoint=True,n_iter=int(model.named_steps['logisticregression'].n_iter_.max())))
        # Non-neural, train-only majority baselines expose question-label imbalance.
        global_counts=pd.Series(y[tr]).value_counts().reindex(LABELS,fill_value=0)
        global_label=global_counts.idxmax()
        qmajor={q:pd.Series(y[tr[G['q'][tr]==q]]).value_counts().reindex(LABELS,fill_value=0).idxmax() for q in np.unique(G['q'])}
        for mode in ['training_global_majority','training_question_majority']:
            for i in te:
                predictions.append(dict(evaluation_type='answer_label_retrained',evaluation=ev,mode=mode,
                    participant_id=G['who'][i],question_id=G['q'][i],cohort=d.iloc[i].cohort,
                    truth=y[i],predicted=global_label if mode=='training_global_majority' else qmajor[G['q'][i]],
                    p_low=None,p_mid=None,p_high=None,review_required=bool(d.iloc[i].review_required)))
    # Existing subject-trained out-of-fold answer predictions are diagnostic, not content-trained.
    old=pd.read_csv(ROOT/'20261109/fixed_vad_classification_comparison/answer_probabilities.csv')
    old=old[((old.condition=='text_reference')&(old['mode']=='text'))|((old.condition=='energy_current')&old['mode'].isin(['audio','fusion']))]
    old=old.merge(d[['participant_id','question_id','answer_label','review_required']],on=['participant_id','question_id'],validate='many_to_one')
    assert len(old)==(120+168+48)*3
    for r in old.itertuples():
        predictions.append(dict(evaluation_type='existing_subject_model_diagnostic',evaluation=r.evaluation,mode=r.mode,
            participant_id=r.participant_id,question_id=r.question_id,cohort=r.cohort,truth=r.answer_label,predicted=r.predicted,
            p_low=r.p_low,p_mid=r.p_mid,p_high=r.p_high,review_required=bool(r.review_required)))
    p=pd.DataFrame(predictions);csv_new(dest,'answer_predictions.csv',p);csv_new(dest,'fold_audit.csv',folds)
    summary=[];qsummary=[]
    for keys,g in p.groupby(['evaluation_type','evaluation','mode']):
        summary.append(dict(zip(['evaluation_type','evaluation','mode'],keys),subset='all_answers',n_people=g.participant_id.nunique(),**metrics(g.truth,g.predicted)))
        sure=g[~g.review_required]
        if len(sure):summary.append(dict(zip(['evaluation_type','evaluation','mode'],keys),subset='not_flagged_for_review_only',n_people=sure.participant_id.nunique(),**metrics(sure.truth,sure.predicted)))
        for q,z in g.groupby('question_id'):qsummary.append(dict(zip(['evaluation_type','evaluation','mode'],keys),question_id=q,**metrics(z.truth,z.predicted)))
    csv_new(dest,'metrics.csv',summary);csv_new(dest,'metrics_by_question.csv',qsummary)
    changes=[]
    for (kind,ev),g in p[p['mode'].isin(MODES)].groupby(['evaluation_type','evaluation']):
        text=g[g['mode']=='text'].set_index(['participant_id','question_id'])
        for mode in ['audio','fusion']:
            other=g[g['mode']==mode].set_index(['participant_id','question_id']).reindex(text.index)
            for pid,q in text.index:
                t=text.loc[(pid,q)];f=other.loc[(pid,q)]
                changes.append(dict(evaluation_type=kind,evaluation=ev,mode=mode,participant_id=pid,question_id=q,truth=t.truth,
                    text=t.predicted,other=f.predicted,improved=bool(t.predicted!=t.truth and f.predicted==t.truth),
                    worsened=bool(t.predicted==t.truth and f.predicted!=t.truth)))
    csv_new(dest,'changes_vs_text.csv',changes)
    csv_new(dest,'rescue_harm_counts.csv',pd.DataFrame(changes).groupby(['evaluation_type','evaluation','mode'])[['improved','worsened']].sum().reset_index())
    # Cluster bootstrap of paired answer accuracy differences; do not treat168 answers as168 independent people.
    boot=[];rng=np.random.default_rng(20261109)
    for (kind,ev,mode),g in pd.DataFrame(changes).groupby(['evaluation_type','evaluation','mode']):
        delta=g.improved.astype(int)-g.worsened.astype(int);by=delta.groupby(g.participant_id).mean().to_numpy()
        draws=by[rng.integers(0,len(by),(5000,len(by)))].mean(1);lo,hi=np.quantile(draws,[.025,.975])
        boot.append(dict(evaluation_type=kind,evaluation=ev,mode=mode,n_people=len(by),accuracy_delta=float(by.mean()),ci_low=float(lo),ci_high=float(hi),
            scope='Fixed OOF predictions; participant bootstrap; no model refit or label-uncertainty correction.'))
    csv_new(dest,'paired_participant_bootstrap.csv',boot)
    # Freeze new labels before reading/presenting any model output; labels never adjusted by accuracy.
    after={str(p):sha(p) for p in protected};assert before==after
    csv_new(dest,'protected_input_hashes.csv',[dict(path=k,sha256=v,unchanged=True) for k,v in before.items()])
    validation=dict(input_files_hash_verified=len(protected),original_files_changed=0,python_bytecode_writes_disabled=sys.dont_write_bytecode,
        new_label_rows=168,participants=28,review_required_answers=int(d.review_required.sum()),
        all_folds_participant_disjoint=True,labels_generated_from_text_not_test_scores=True,
        old_subject_models_not_overwritten=True,existing_content_labels_not_copied=True,
        grading_source_sha256=sha(judgments_path),rubric_sha256=sha(rubric),
        human_verified_ground_truth=False,independent_external_validation=False,
        text_input='Existing sentence_score and vocabulary_score only; not grader label or reason.',
        script_sha256=sha(Path(__file__)))
    json_new(dest,'validation.json',validation)
    report(dest,d,p,pd.DataFrame(summary),pd.DataFrame(changes))
    print('OUTPUT',dest)
    print(dist.to_string());print(pd.DataFrame(summary).query("subset=='all_answers'")[['evaluation_type','evaluation','mode','correct','n_answers','accuracy','macro_f1']].to_string(index=False))

def report(dest,d,p,summary,changes):
    lines=['# 新規回答内容ラベルによる3モデルの評価','',
        '## 目的・採点方法','',
        '各回答の内容が無回答・誤答／部分正答／中核を捉えた正答のどれかを評価するため、資料と168回答をCodexが読んで新しい暫定3段階ラベルを作成した。既存のテスト得点クラスや過去AIラベルを転記していない。採点理由と原文を新規CSVに保存した。',
        '', '分析者には過去の分析知識があるため、独立・盲検の第三者採点とは呼ばない。人間確定の正解でもない。話し方・発話長・専門語数だけでは採点していない。曖昧な変換や混合回答には要確認印を付けた。',
        '', '## ラベル分布','', '| 設問 | 低 | 中 | 高 |','|---|---:|---:|---:|']
    for q,g in d.groupby('question_id'):
        counts=g.answer_label.value_counts();lines.append(f'| {q} | {counts.get("低",0)} | {counts.get("中",0)} | {counts.get("高",0)} |')
    counts=d.answer_label.value_counts();lines+= [f'| 合計 | {counts.get("低",0)} | {counts.get("中",0)} | {counts.get("高",0)} |','',
        f'要確認は{int(d.review_required.sum())}回答。q2は室温の熱だけで発電するように読める、q3は輸送層を発電層と呼ぶという質問側の問題がある。資料の記述を基準にした。高がない設問があっても、分布をそろえるために格上げしていない。',
        '', '## 方法','',
        '新ラベルに対する予測性能を調べるため、テキスト2特徴（文章難易度・専門語彙難易度）、音声3特徴（発声待ち・連続発話・内部発話割合）、統合5特徴を、同じLR C=.1・L2・balancedへ入力した。音声の基準相対差・質問中央値、補完・RobustScalerは学習側だけで求めた。6回答を個人ラベルへ集約せず、各回答の確率が最大のクラスを予測とした。',
        '', '旧20名LOPO（120回答）、28名LOPO（168回答）、旧20名学習→追加8名（48回答）を区別した。同じ人の6回答を全て評価側へ置き、学習との話者重複を防いだ。新ラベルを特徴には入れていない。',
        '', 'また、以前の被験者ラベルで学習したモデルの回答別予測も新ラベルに照合した。こちらは推定対象が違う既存モデルの診断であり、今回の回答内容を学習したモデルの性能とは別に示す。',
        '', '## 結果1：新しい回答ラベルで学習し直した比較','',
        '| 評価 | 方法 | 正解／回答数 | Accuracy | Macro-F1 |','|---|---|---:|---:|---:|']
    names={'text':'テキストのみ','audio':'音声のみ','fusion':'テキスト＋音声','training_global_majority':'学習側全体の多数派','training_question_majority':'学習側設問別の多数派'}
    allm=summary[summary.subset=='all_answers']
    for ev in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for mode in MODES+['training_global_majority','training_question_majority']:
            r=allm[(allm.evaluation_type=='answer_label_retrained')&(allm.evaluation==ev)&(allm['mode']==mode)].iloc[0]
            lines.append(f'| {ev} | {names[mode]} | {int(r.correct)}/{int(r.n_answers)} | {r.accuracy*100:.1f}% | {r.macro_f1:.3f} |')
    lines+=['','## 結果2：既存の被験者ラベル学習モデルを新ラベルへ照合','',
        '| 評価 | 方法 | 正解／回答数 | Accuracy | Macro-F1 |','|---|---|---:|---:|---:|']
    for ev in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for mode in MODES:
            r=allm[(allm.evaluation_type=='existing_subject_model_diagnostic')&(allm.evaluation==ev)&(allm['mode']==mode)].iloc[0]
            lines.append(f'| {ev} | {names[mode]} | {int(r.correct)}/{int(r.n_answers)} | {r.accuracy*100:.1f}% | {r.macro_f1:.3f} |')
    lines+=['','## 音声追加による救済・悪化','',
        '| 評価の種類 | 分割 | テキスト不正解→統合正解 | テキスト正解→統合不正解 |', '|---|---|---:|---:|']
    for (kind,ev),g in changes[changes['mode']=='fusion'].groupby(['evaluation_type','evaluation']):lines.append(f'| {kind} | {ev} | {int(g.improved.sum())} | {int(g.worsened.sum())} |')
    lines+=['','## 解釈の注意','',
        '- 今回の正解はAIが文章内容から付けた暫定ラベル。被験者全体の点数ラベルとは異なり、以前の個人精度82.1%等とは直接比較しない。',
        '- テキストのみは今回の採点処理そのものではなく、既存の難易度2数値を使うLRである。意味や正誤を網羅したテキストモデルとの比較ではない。',
        '- 設問によって高・中・低の割合が偏る。学習側の設問別多数派にも勝てるか確認し、Accuracyだけで発話が理解を捉えたと主張しない。',
        '- 168回答を168人の独立データとは扱わない。対応精度差の参考区間は参加者単位で再標本化し、固定予測への不確実性のみを示した。',
        '- review_requiredのない回答だけの補助指標はmetrics.csvに保存した。評価対象を限定したもので、信頼できる人間正解に置き換えたものではない。',
        '- 今回の3音声特徴は過去に被験者ラベルで選ばれたもの。回答別の最適特徴を確定する研究とは区別する。',
        '- 全28名は分析済みであり、今回の新ラベル・方式を独立な新規参加者で確認したわけではない。',
        '', '## 出力と原本保護','',
        '`新規_回答内容ラベル168.csv` に原文・理由・要確認印、`answer_predictions.csv` に全回答の3モデル予測、`metrics.csv` と `metrics_by_question.csv` に指標、`changes_vs_text.csv` に個別の改善・悪化を保存した。混同行列は低・中・高の順でmetrics.csvのcm列に保存した。',
        '', '`protected_input_hashes.csv` と `validation.json` で既存入力の不変を確認した。出力はこの新規フォルダの新規runディレクトリだけ。既存正解ラベル・音声・モデル・文字起こし等に編集・追記・上書き・削除・移動・名前変更を行っていない。','']
    md_new(dest,'結果報告.md','\n'.join(lines))

if __name__=='__main__':main()
