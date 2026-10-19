"""20名120回答で固定2モデルをLOPO評価後、全データで学習して保存する。"""
from pathlib import Path
import argparse,json,warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from sklearn.exceptions import ConvergenceWarning
from model_utils import (AUDIO,TEXT,MODES,LABELS,SETTINGS,FORMAT_VERSION,sha256,
    extract_audio,fit_preprocessor,transform,classifier,probabilities,aggregate,predict_frame)

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def metrics(y,p):
    cm=confusion_matrix(y,p,labels=LABELS)
    return dict(accuracy=float(accuracy_score(y,p)),macro_f1=float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),
        middle_recall=float(cm[1,1]/cm[1].sum()),confusion_matrix=cm.tolist(),correct=int(np.trace(cm)),n=20)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--overwrite',action='store_true');args=ap.parse_args()
    out=HERE/'artifacts'
    if out.exists() and any(out.iterdir()) and not args.overwrite: raise ValueError('成果物が存在します。再学習には --overwrite が必要です')
    out.mkdir(exist_ok=True)
    files={
        'text':ROOT/'20260810/best_model_predictions_all_120_answers.csv',
        'audio':ROOT/'20260911/participant_level_revalidation/refined_fluency_features_120.csv',
        'normal':ROOT/'20260914/speaker_question_calibrated_gate/normal_refined_features_20.csv',
        'scores':ROOT/'score.csv',
        'reference_predictions':ROOT/'20261009/participant_first_validation/participant_predictions.csv',
    }
    hashes={str(p):sha256(p) for p in files.values()}
    t=pd.read_csv(files['text']);a=pd.read_csv(files['audio']);n=pd.read_csv(files['normal'])
    t['response_id']=t.audio_file.str.replace(r'\.wav$','',regex=True)
    t['question_id']='q'+t.question_no.astype(str)
    d=t[['response_id','participant_id','question_id','true_label',*TEXT]].merge(
        a[['response_id',*AUDIO]],on='response_id',validate='one_to_one').merge(
        n[['participant_id',*['normal_'+f for f in AUDIO]]],on='participant_id',validate='many_to_one')
    d=d.sort_values(['participant_id','question_id']).reset_index(drop=True)
    score=pd.read_csv(files['scores'],encoding='cp932').rename(columns={'参加者ID':'participant_id','クラスタ':'score_label'})
    check=d.merge(score[['participant_id','score_label']],on='participant_id',validate='many_to_one')
    assert len(check)==120 and check.true_label.eq(check.score_label).all()
    assert len(d)==120 and d.participant_id.nunique()==20 and d.response_id.is_unique
    assert d.groupby('participant_id').question_id.apply(lambda x:set(x)==set('q'+str(i) for i in range(1,7))).all()
    assert d.groupby('participant_id').true_label.nunique().eq(1).all()
    assert np.isfinite(d[[*AUDIO,*TEXT,*['normal_'+f for f in AUDIO]]].to_numpy(float)).all()
    # 実運用の抽出関数で140音声を再抽出。学習用CSVだけの一致確認ではない。
    raw=[];maxerr=0.;normal_paths={}
    for r in n.to_dict('records'):
        p=ROOT/'audio_inputs/normal'/r['normal_audio_file'];normal_paths[r['participant_id']]=p
        hashes[str(p)]=sha256(p);v,qc=extract_audio(p)
        maxerr=max(maxerr,max(abs(v[f]-r['normal_'+f]) for f in AUDIO))
        raw.append(dict(recording_id=p.stem,kind='normal',**v,**qc))
    for i,r in enumerate(d.to_dict('records'),1):
        p=ROOT/'audio_inputs'/f"{r['response_id']}.wav";hashes[str(p)]=sha256(p)
        v,qc=extract_audio(p);maxerr=max(maxerr,max(abs(v[f]-r[f]) for f in AUDIO))
        raw.append(dict(recording_id=p.stem,kind='answer',**v,**qc))
        if i%20==0: print(f'[音声抽出再現確認] {i}/120 + 基準音声20件',flush=True)
    assert maxerr<1e-6, maxerr
    pd.DataFrame(raw).to_csv(out/'raw_extraction_verification_140.csv',index=False,encoding='utf-8-sig')
    warnings.simplefilter('error',ConvergenceWarning)
    ps={m:np.zeros((120,3)) for m in MODES};folds=[]
    for i,pid in enumerate(d.participant_id.unique(),1):
        tr=d[d.participant_id.ne(pid)];te=d[d.participant_id.eq(pid)]
        prep=fit_preprocessor(tr)
        assert set(tr.participant_id).isdisjoint(te.participant_id)
        for mode in MODES:
            model=classifier().fit(transform(tr,prep,mode),tr.true_label)
            ps[mode][te.index]=probabilities(model,transform(te,prep,mode))
            folds.append(dict(mode=mode,held_out=pid,train_participants=19,train_answers=len(tr),
                test_answers=len(te),preprocessor=prep,n_iter=model[-1].n_iter_.tolist()))
        print(f'[被験者分離LOPO] {i}/20',flush=True)
    allpred=[];answers=[];results={};ref=pd.read_csv(files['reference_predictions'])
    for mode in MODES:
        group=[]
        for pid,g in d.groupby('participant_id',sort=True):
            p=aggregate(ps[mode][g.index]);y=str(g.true_label.iloc[0])
            group.append(dict(mode=mode,participant_id=pid,true_label=y,predicted_label=str(LABELS[p.argmax()]),
                **{'prob_'+str(label):float(p[j]) for j,label in enumerate(LABELS)}))
        z=pd.DataFrame(group);results[mode]=metrics(z.true_label,z.predicted_label)
        expected=ref[ref.method.eq(mode+'__answer_first')].set_index('participant_id')
        assert z.set_index('participant_id').predicted_label.eq(expected.loc[z.participant_id,'predicted_label'].to_numpy()).all()
        allpred.extend(group)
        for i,r in d.iterrows():
            p=ps[mode][i];answers.append(dict(mode=mode,response_id=r.response_id,participant_id=r.participant_id,
                participant_label=r.true_label,diagnostic_prediction=str(LABELS[p.argmax()]),
                **{'prob_'+str(label):float(p[j]) for j,label in enumerate(LABELS)}))
        prep=fit_preprocessor(d);x=transform(d,prep,mode);model=classifier().fit(x,d.true_label)
        bundle=dict(format_version=FORMAT_VERSION,mode=mode,pipeline=model,preprocessor=prep,
            feature_names=([*TEXT,*AUDIO] if mode=='text_audio' else AUDIO),labels=LABELS.tolist(),
            audio_settings=SETTINGS,expected_questions=['q'+str(i) for i in range(1,7)],
            training_domain='perovskite',training_participants=sorted(d.participant_id.unique().tolist()),
            text_ranges={f:[float(d[f].min()),float(d[f].max())] for f in TEXT},
            target='被験者の読解後テスト由来の低・中・高。回答内容の正誤や事前知識量そのものではない',
            evaluation=results[mode],evaluation_scope='探索的な既存20名の固定条件LOPO。特徴選択のバイアスを含む')
        target=out/f'{mode}_model.joblib';joblib.dump(bundle,target)
        loaded=joblib.load(target)
        assert np.array_equal(predict_frame(bundle,d),predict_frame(loaded,d))
        results[mode]['model_sha256']=sha256(target)
    pd.DataFrame(allpred).to_csv(out/'lopo_participant_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(answers).to_csv(out/'lopo_answer_diagnostics.csv',index=False,encoding='utf-8-sig')
    d.to_csv(out/'training_features_120.csv',index=False,encoding='utf-8-sig')
    manifest=[]
    for r in d.to_dict('records'):
        manifest.append(dict(participant_id=r['participant_id'],session_id='perovskite',question_id=r['question_id'],
            answer_audio=str(ROOT/'audio_inputs'/f"{r['response_id']}.wav"),normal_audio=str(normal_paths[r['participant_id']]),
            sentence_score=r['sentence_score'],vocabulary_score=r['vocabulary_score']))
    pd.DataFrame(manifest).to_csv(out/'existing_data_manifest.csv',index=False,encoding='utf-8-sig')
    for name,data in [('metrics.json',results),('lopo_fold_preprocessing.json',folds)]:
        (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    assert all(sha256(p)==h for p,h in hashes.items())
    import sklearn
    (out/'provenance.json').write_text(json.dumps(dict(input_sha256=hashes,inputs_unchanged=True,
        sklearn_version=sklearn.__version__,raw_extraction_max_abs_error=maxerr,
        historical_prediction_match=True,serialization_probability_exact_match=True,
        features_reselected=False,parameters_searched=False,audio_settings=SETTINGS,
        code_sha256={p.name:sha256(p) for p in [HERE/'model_utils.py',Path(__file__)]}),ensure_ascii=False,indent=2))
    report=['# 音声のみ・テキスト＋音声モデルの構築結果','',
        '20名120回答の既存ラベルで、固定3特徴・固定C=0.1の2モデルを学習。0.15秒区切りを維持した。0.35秒での分類性能は本作業では未検証。', '',
        '|モデル|Accuracy|Macro-F1|中Recall|混同行列（低・中・高）|','|---|---:|---:|---:|---|']
    for mode,m in results.items():
        report.append(f"|{mode}|{m['accuracy']:.1%}（{m['correct']}/20）|{m['macro_f1']:.3f}|{m['middle_recall']:.1%}|{m['confusion_matrix']}|")
    report+=['','各LOPO分割で評価者の全6回答を除外し、残る19名だけで話者補正の定数・質問別中央値・欠損補完・尺度変換・LRを学習した。特徴と条件は以前の全20名での探索に基づくため、特徴選択まで含めた独立評価ではない。未知データの精度を保証しない。', '',
        '各回答の予測確率を算出し、上位2クラスの確率差（下限0.05）を重みに6回答をまとめ、被験者ラベルを出す。回答ごとの確率は診断用で、回答の正解ラベルとはみなさない。', '',
        '音声3特徴は録音開始から初回活動までの時間、内部発話割合、連続発話時間。基準音声との差を安定化相対差へ変換し、学習側の質問別中央値を差し引く。統合版は文章難易度と専門語彙難易度を同じLRに入力する。', '',
        f'実運用と同じ音声抽出器で回答120件と通常会話20件を再抽出し、保存済み特徴との最大絶対誤差は{maxerr:.3g}。既存の被験者予測と2モデルとも一致。保存前後の確率も完全一致した。', '',
        '最終保存モデルは全20名で再学習したもの。全学習データへの再推定はLOPOではなく動作確認である。未知分野・資料閲覧条件の変更・収録条件の変更は分布の変化として別評価が必要。新しいq1に旧q1の補正値を自動適用しない。', '',
        '統合版のテキスト指標は既存保存値を使用した。新規文字起こしからのASR・文章難易度・専門語彙DB検索は本ツールでは実施しない。学習時と同じ尺度の2指標をCSVで与える。研究音声の外部送信、DB更新、既存モデルの上書きは行っていない。']
    (HERE/'モデル構築と検証結果.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(json.dumps(results,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
