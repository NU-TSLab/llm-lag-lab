"""固定モデルで新8名を評価。ネットワークはlocalhost DBの読み取りのみ。"""
from pathlib import Path
import os, sys, json, importlib.util, functools, argparse
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--allow-text-drift',action='store_true',help='過去特徴の不一致を明示した暫定評価。モデルは変更しない')
parser.add_argument('--reuse-text-features',action='store_true',help='同じ入力の保存済み48特徴を再利用する')
args=parser.parse_args()
sys.path[:0]=[str(ROOT),str(ROOT/'20261019/comprehension_models')]
import numpy as np
import pandas as pd
import joblib, psycopg2
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
from scipy.stats import binomtest
from model_utils import LABELS, AUDIO, TEXT, predict_frame, aggregate, sha256

def save(df,name): df.to_csv(OUT/name,index=False,encoding='utf-8-sig')
spec=importlib.util.spec_from_file_location('historical_text', ROOT/'20260803/理解度推定.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
models=ROOT/'20261019/comprehension_models/artifacts'
hashes={str(models/f'{m}_model.joblib'):sha256(models/f'{m}_model.joblib') for m in ['audio','text_audio']}
source=ROOT/'20261022/audio_inference_8/predictions'
meta=json.loads((source/'prediction_metadata.json').read_text())
assert all(sha256(p)==h for p,h in meta['input_sha256'].items())
d=pd.read_csv(source/'extracted_features.csv')
old=pd.read_csv(ROOT/'score.csv',encoding='cp932')
score_path=ROOT/'20261019/comprehension_models/input_audio/score.csv'
scores=pd.read_csv(score_path,encoding='utf-8-sig')
for _,r in scores.iterrows():
    expected=set(old.loc[old['テスト点数'].eq(r['テスト点数']),'クラスタ'])
    assert expected=={r['クラスタ']}, '過去の同得点ラベルと不一致'
save(scores,'ground_truth.csv')
for i,r in d.iterrows():
    path=ROOT/'20261019/comprehension_models/transcriptions/session1/text'/f'{r.participant_id}_{r.question_id}.txt'
    text=path.read_text(encoding='utf-8-sig').strip()
    assert text, f'空の文字起こし: {path.name}'
    d.loc[i,'transcription']=text
    hashes[str(path)]=sha256(path)
hashes[str(score_path)]=sha256(score_path)
conn=psycopg2.connect(legacy.DATABASE_URLS['Perovskite_db'],connect_timeout=10,
    options='-c default_transaction_read_only=on -c statement_timeout=30000')
conn.set_session(readonly=True,autocommit=True)
with conn.cursor() as cur:
    cur.execute('SHOW transaction_read_only');assert cur.fetchone()[0]=='on'
    counts={}
    for table in ['sentence_difficulty','technical_terms','vocab_difficulty']:
        cur.execute(f'SELECT count(*) FROM {table}');counts[table]=cur.fetchone()[0]
print('DB読み取り専用確認:',counts,flush=True)
import spacy
nlp=spacy.load('ja_ginza')
print('GiNZA利用可能。ローカル埋め込みロード中',flush=True)
# 同じ候補抽出関数を使用し、spaCyモデルの再ロードだけを省く。
original_load=spacy.load
spacy.load=lambda name,*a,**kw: nlp if name=='ja_ginza' else original_load(name,*a,**kw)
repo=legacy.PerovskiteRepository.__new__(legacy.PerovskiteRepository)
repo.connection=conn
repo.embedder=legacy.PlamoEmbedder()
repo.embedder.model.eval()
repo.embedder.encode=functools.lru_cache(maxsize=2000)(repo.embedder.encode)
print('モデルロード完了。過去3回答の特徴再現確認',flush=True)
historical=pd.read_csv(ROOT/'20260810/best_model_predictions_all_120_answers.csv')
checks=[]
for i in [0,7,14]:
    r=historical.iloc[i]
    s=repo.sentence_score(r.corrected_transcription,r.participant_id)
    v=repo.vocabulary_score(r.corrected_transcription)
    checks.append(dict(audio_file=r.audio_file,sentence_old=r.sentence_score,sentence_now=s,
                       vocabulary_old=r.vocabulary_score,vocabulary_now=v,
                       sentence_abs_diff=abs(s-r.sentence_score),vocabulary_abs_diff=abs(v-r.vocabulary_score)))
    save(pd.DataFrame(checks),'historical_text_reproduction.csv')
    print('再現確認',r.audio_file,s,v,flush=True)
text_reproduced=max(z['sentence_abs_diff'] for z in checks)<=1e-4 and max(z['vocabulary_abs_diff'] for z in checks)<=1e-4
if not text_reproduced:
    if not args.allow_text_drift:
        raise RuntimeError('過去特徴値が再現しない。DB・モデル差を調査するまで比較を停止')
    print('注意: 過去の語彙特徴不一致あり。現在の抽出環境による暫定評価として継続',flush=True)
if args.reuse_text_features:
    cached=pd.read_csv(OUT/'input_features_48.csv')
    assert len(cached)==len(d)==48
    for col in ['participant_id','question_id','transcription']:
        assert cached[col].equals(d[col]), col
    for col in [*AUDIO,*['normal_'+f for f in AUDIO]]:
        assert np.allclose(cached[col],d[col],atol=1e-12,rtol=0)
    d=cached
    print('入力一致確認済み。48件の保存済みテキスト特徴を再利用',flush=True)
else:
    for i,r in d.iterrows():
        d.loc[i,'sentence_score']=repo.sentence_score(r.transcription,r.participant_id)
        d.loc[i,'vocabulary_score']=repo.vocabulary_score(r.transcription)
        d.loc[i,'term_candidates']=json.dumps(legacy.term_candidates(r.transcription),ensure_ascii=False)
        save(d.iloc[:i+1],'text_features_progress.csv')
        print(f'[テキスト特徴] {i+1}/48: {r.participant_id} {r.question_id}',flush=True)
conn.close()
save(d,'input_features_48.csv')
answers=[];persons=[];bundles={}
for mode in ['audio','text_audio']:
    b=joblib.load(models/f'{mode}_model.joblib');bundles[mode]=b
    prob=predict_frame(b,d)
    for i,r in d.iterrows():
        answers.append(dict(mode=mode,participant_id=r.participant_id,question_id=r.question_id,
            diagnostic_label=LABELS[prob[i].argmax()],**{'prob_'+z:prob[i,j] for j,z in enumerate(LABELS)}))
    for pid,g in d.groupby('participant_id'):
        p=aggregate(prob[g.index]);label=LABELS[p.argmax()]
        true=scores.loc[scores['参加者ID'].eq(pid),'クラスタ'].iloc[0]
        persons.append(dict(mode=mode,participant_id=pid,true_label=true,predicted_label=label,correct=label==true,
                            **{'prob_'+z:p[j] for j,z in enumerate(LABELS)}))
ans=pd.DataFrame(answers);per=pd.DataFrame(persons)
prev=pd.read_csv(source/'participant_predictions.csv').set_index('participant_id')
now=per[per['mode'].eq('audio')].set_index('participant_id')
assert np.allclose(prev.loc[now.index,['prob_'+z for z in LABELS]],now[['prob_'+z for z in LABELS]],atol=1e-12,rtol=0)
save(ans,'answer_predictions.csv');save(per,'participant_predictions.csv')
comparison=scores.rename(columns={'参加者ID':'participant_id','テスト点数':'test_score','クラスタ':'true_label'})
metrics=[]
for mode in ['audio','text_audio']:
    g=per[per['mode'].eq(mode)]
    comparison=comparison.merge(g[['participant_id','predicted_label','correct']].rename(columns={'predicted_label':mode+'_prediction','correct':mode+'_correct'}),on='participant_id')
    cm=confusion_matrix(g.true_label,g.predicted_label,labels=LABELS)
    pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(OUT/f'confusion_{mode}.csv',encoding='utf-8-sig')
    metrics.append(dict(mode=mode,correct=int(g.correct.sum()),n=len(g),accuracy=accuracy_score(g.true_label,g.predicted_label),
        macro_f1_3class=f1_score(g.true_label,g.predicted_label,labels=LABELS,average='macro',zero_division=0),
        macro_f1_supported=f1_score(g.true_label,g.predicted_label,labels=['低','中'],average='macro',zero_division=0),
        low_recall=cm[0,0]/cm[0].sum(),middle_recall=cm[1,1]/cm[1].sum(),high_recall=None,
        confusion_matrix=cm.tolist()))
save(comparison,'participant_comparison.csv')
improved=int((~comparison.audio_correct & comparison.text_audio_correct).sum())
worse=int((comparison.audio_correct & ~comparison.text_audio_correct).sum())
paired_p=binomtest(improved,improved+worse,.5).pvalue if improved+worse else 1.
audit=dict(model_and_text_hashes=hashes,db_counts=counts,db_readonly=True,external_upload=False,retrained=False,
    same_questions_confirmed=True,improved=improved,worsened=worse,mcnemar_exact_p=paired_p,metrics=metrics,
    historical_reproduction=checks,text_pipeline_reproduced=bool(text_reproduced),
    evaluation_status='provisional_text_pipeline_drift' if not text_reproduced else 'fixed_pipeline')
assert all(sha256(p)==h for p,h in hashes.items())
(OUT/'evaluation.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(metrics,ensure_ascii=False,indent=2));print(comparison.to_string(index=False))
