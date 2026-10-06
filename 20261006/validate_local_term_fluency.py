"""Local-only exploratory measurements; no classification or source modifications."""
from pathlib import Path
import json, re, hashlib
import numpy as np
import pandas as pd
import librosa
from scipy.stats import spearmanr
from sudachipy import dictionary, tokenizer
from term_speech_analysis import TERMS, norm, mora, markdown

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent/'local_term_fluency_validation'
TOK=dictionary.Dictionary().create()
# Exclude domain-related words even when not one of the 18 measurement targets.
DOMAIN=['電池','電子','正孔','輸送','発電','半導体','電荷','結晶','吸収','光','電気','効率','エネルギー','伝導','金属','酸素','水分','水素','材料','シリコン','ペロブスカイト','イオン','鉛','スズ','ヒステリシス','バンド']
DOMAIN+=['電','ペロブス','アンモニウム','メチル','ホール','ナノ','マイクロ','クリーンルーム','セル','分子','元素','誘導','親和性','撥水','溶解','化学','物理','物質','膜','逆流','結合','吸着','塗布','毒性','理論値','充電','層']
FILLERS={'あっ','えー','えっと','えーと','あの','うーん','いや','っけ','かな'}

def save(df,name):df.to_csv(OUT/name,index=False,encoding='utf-8-sig')
def reading(word):
    ts=TOK.tokenize(word,tokenizer.Tokenizer.SplitMode.C)
    if not ts or any(t.is_oov() for t in ts):return None
    r=''.join(t.reading_form() for t in ts)
    return r if re.fullmatch('[ァ-ヶー]+',r) else None
def signal(path):
    y,sr=librosa.load(path,sr=16000)
    db=20*np.log10(librosa.feature.rms(y=y,frame_length=512,hop_length=160)[0]+1e-10)
    threshold=max(np.percentile(db,10)+.35*(np.percentile(db,90)-np.percentile(db,10)),db.max()-30)
    return db,threshold,len(y)/sr
def pause(db,t,start,offset=0):
    a=max(0,min(len(db),int((start+offset)/.01)))
    n=0
    for active in (db[max(0,a-100):a]>t)[::-1]:
        if active:break
        n+=1
    return n*.01
def bh(p):
    p=np.asarray(p);out=np.full(len(p),np.nan);ix=np.where(np.isfinite(p))[0]
    ix=ix[np.argsort(p[ix])];out[ix]=np.minimum(1,np.minimum.accumulate((p[ix]*len(ix)/np.arange(1,len(ix)+1))[::-1])[::-1]);return out
def corr(x,y):
    if len(x)<4 or len(np.unique(x))<2 or len(np.unique(y))<2:return np.nan,np.nan
    r,p=spearmanr(x,y);return float(r),float(p)

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    old=pd.read_csv(ROOT/'20261006/term_speech_results/term_occurrences.csv')
    scores=pd.read_csv(ROOT/'score.csv',encoding='cp932').rename(columns={'参加者ID':'participant_id','テスト点数':'score','クラスタ':'label'})
    controls=[];events=[];audits=[];normal=[]
    for path in sorted((ROOT/'audio_inputs/normal').glob('*.wav')):
        db,t,dur=signal(path)
        normal.append({'participant_id':path.stem.split('_')[0],'file':str(path.relative_to(ROOT)),'duration':dur,'inactive_ratio':float((db<=t).mean()),'has_transcript':path.with_suffix('.txt').exists()})
    save(pd.DataFrame(normal),'normal_audio_inventory.csv')
    for n,path in enumerate(sorted((ROOT/'audio_inputs').glob('*_q[1-6].wav')),1):
        pid,q=path.stem.rsplit('_',1)
        jp=ROOT/'20260803/audio_pipeline/step1_outputs_large_v3'/f'{path.stem}.word_timestamps.json'
        data=json.loads(jp.read_text());ref=path.with_suffix('.txt').read_text(encoding='utf-8-sig');rn=norm(ref)
        db,t,dur=signal(path);target=old[old.response_id==path.stem];good=target[target.analysis_eligible]
        cc=[]
        for w in data['morphological_words']:
            a,b=float(w['start']),float(w['end']);word=w['word'];rd=reading(word)
            if w['pos'] not in ['NOUN','VERB','ADJ'] or w.get('probability',0)<.8 or b-a<.08 or not rd or word in FILLERS:continue
            # Reject morphological boundaries interpolated inside an ASR timing unit.
            if not any(abs(a-u['start'])<.001 for u in data['word_units']):continue
            if not any(abs(b-u['end'])<.001 for u in data['word_units']):continue
            if norm(word) not in rn or any(v in word for v in DOMAIN) or any(v in word for v in TERMS):continue
            if any(a<r.end_seconds and b>r.start_seconds for r in target.itertuples()):continue
            count=mora(rd)
            if count<2:continue
            cc.append({'response_id':path.stem,'participant_id':pid,'word':word,'reading':rd,'mora_count':count,'start':a,'end':b,'seconds_per_mora':(b-a)/count})
        controls.extend(cc)
        for r in good.to_dict('records'):
            a,b=r['start_seconds'],r['end_seconds'];mc=mora(r['reading'])
            near=[w for w in cc if min(abs(w['end']-a),abs(w['start']-b))<=10 and .5*mc<=w['mora_count']<=2*mc]
            near=sorted(near,key=lambda w:min(abs(w['end']-a),abs(w['start']-b)))[:3]
            baseline=float(np.median([w['seconds_per_mora'] for w in near])) if len(near)>=2 else np.nan
            broad=float(np.median([w['seconds_per_mora'] for w in cc])) if len(cc)>=2 else np.nan
            r.update({'local_control_count':len(near),'local_control_words':' / '.join(w['word'] for w in near),'local_control_seconds_per_mora':baseline,'slowdown_ratio':r['seconds_per_mora']/baseline,'answer_control_ratio':r['seconds_per_mora']/broad,'pause_seconds':pause(db,t,a),'pause_threshold_minus3':pause(db,t-3,a),'pause_threshold_plus3':pause(db,t+3,a),'pause_start_minus40ms':pause(db,t,a,-.04),'pause_start_plus40ms':pause(db,t,a,.04),'ratio_duration_minus80ms':max(0,b-a-.08)/mc/baseline,'ratio_duration_plus80ms':(b-a+.08)/mc/baseline})
            events.append(r)
        audits.append({'response_id':path.stem,'participant_id':pid,'wav_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'reference_matches_cached':rn==norm(data['human_reference']),'asr_cer':data.get('character_error_rate'),'reference_filler_strings':len(re.findall('えーと|えっと|あの|えー|うーん',ref)),'asr_filler_strings':len(re.findall('えーと|えっと|あの|えー|うーん',data['asr_text'])),'eligible_term_count':len(good),'control_count':len(cc),'measurement_status':'eligible_terms' if len(good) else 'no_eligible_detection_NOT_zero','reference_text':ref,'asr_text':data['asr_text']})
        if n%20==0:print(f'{n}/120',flush=True)
    e=pd.DataFrame(events);save(pd.DataFrame(controls),'control_word_measurements.csv');save(pd.DataFrame(audits),'transcript_and_coverage_audit.csv')
    features=['pause_seconds','seconds_per_mora','slowdown_ratio']
    for f in features:
        valid=e[f].notna();counts=e[valid].groupby(['term','question_id']).participant_id.nunique()
        eligible=e.apply(lambda r:counts.get((r.term,r.question_id),0)>=3,axis=1)&valid
        e[f+'_centered']=np.nan
        e.loc[eligible,f+'_centered']=e.loc[eligible,f]-e.loc[eligible].groupby(['term','question_id'])[f].transform('median')
    save(e,'term_local_features.csv')
    selected=features+[f+'_centered' for f in features]+['answer_control_ratio','pause_threshold_minus3','pause_threshold_plus3','pause_start_minus40ms','pause_start_plus40ms','ratio_duration_minus80ms','ratio_duration_plus80ms']
    participants=e.groupby('participant_id')[selected].median().reset_index().merge(scores,on='participant_id',validate='one_to_one')
    save(participants,'participant_features.csv')
    rng=np.random.default_rng(20261006);results=[]
    for f in selected:
        z=participants[[f,'score']].dropna();x=z[f].to_numpy();y=z.score.to_numpy();rho,p=corr(x,y)
        boot=[]
        for _ in range(2000):
            ix=rng.integers(0,len(z),len(z));v,_=corr(x[ix],y[ix])
            if np.isfinite(v):boot.append(v)
        lo,hi=np.percentile(boot,[2.5,97.5]) if boot else [np.nan,np.nan]
        jack=[corr(np.delete(x,i),np.delete(y,i))[0] for i in range(len(z))]
        results.append({'feature':f,'n_participants':len(z),'rho':rho,'p':p,'bootstrap_low':lo,'bootstrap_high':hi,'leave_one_out_rho_min':np.nanmin(jack),'leave_one_out_rho_max':np.nanmax(jack)})
    stats=pd.DataFrame(results);stats['q_primary6']=np.nan;stats.loc[:5,'q_primary6']=bh(stats.loc[:5,'p']);stats['q_all13']=bh(stats.p);save(stats,'correlations_and_sensitivity.csv')
    audit=e.sort_values(['local_control_count','asr_probability']).head(30).copy();audit['human_boundary_check']='未確認';audit['actual_reading']='';audit['repair_or_filler']='';save(audit,'listening_audit_30.csv')
    mapping=pd.DataFrame([{'term':k,'canonical_reading':v,'mora_count':mora(v)} for k,v in TERMS.items()]);save(mapping,'term_reading_dictionary.csv')
    report=f'''# 専門語周辺の話速・ポーズ：追加検証

## 実施範囲
120回答と通常会話20音声をローカルで確認。既存ファイルは変更せず、外部送信・モデルダウンロードなし。MFAはコマンド・当該Python環境のパッケージとも見つからず未使用。既存Whisper large-v3単語時刻を用いた暫定解析である。MFAによる位置合わせ、聴取による誤読・言い直し確認は完了していない。

## 文字起こしの確認
現在の120文字起こしは既存JSONのhuman_referenceと正規化後に一致する。これは逐語性の証明ではない。文字起こしとASRのフィラー文字列数を対照CSVへ保存したが、文字列一致の数であり正しいフィラー注釈ではない。ASRは実際の誤読を補正したり、フィラーを省略する可能性があり、どちらの文章も真の発話記録と断定しない。元文を再修正していない。

## 測定方法
対象語18語と前回の採用条件を固定。1モーラ当たり時間は単語区間秒数÷標準読みのモーラ数。標準読みは実際に発した音の数ではなく近似。直前ポーズはRMS閾値以下の連続区間を最大1秒まで測る。無声子音・境界誤差の影響を受ける。

比較語は同じ回答内の名詞・動詞・形容詞から、対象語・関連分野語・専門語の断片・フィラー、辞書未知語、ASR確率0.8未満、0.08秒未満、文字起こしにない表記を除外。既存形態素時刻には文字数で補間された境界があるため、元ASR単位の開始・終了に一致しない比較語も除外した。Sudachi辞書の読みを使用。一般語と保証された語ではなく「一般語候補」である。初回計算後に比較語一覧と時刻生成処理を点検し、専門語断片・フィラー・補間境界の除外を追加した。得点や相関が良くなる語を選ぶ処理は行っていない。
専門語の前後10秒以内で、モーラ数が専門語の0.5～2倍の候補から近い3語まで選択し、2語以上ある場合に中央値を基準にする。

**減速比＝専門語の秒/モーラ÷周辺比較語の秒/モーラ**。1より大きければ周辺語より遅く、1未満なら速い。同じ人・同じ回答内で比較することで話速の個人差を部分的に抑えるが、強調や文中位置は未補正。
専門語未検出・比較語不足は欠損とし、0で埋めない。同一語・同一質問を3名以上が発した場合に、その中央値を差し引いた指標も作成した。これは探索的な群比較で、未知被験者評価用の補正器ではない。

## 対象数
専門語110出現、周辺比較語を2語以上確保したもの{e.slowdown_ratio.notna().sum()}出現、{e[e.slowdown_ratio.notna()].participant_id.nunique()}名。通常会話音声は20件存在するが文字起こしがなく、モーラ話速による基準には使用できなかった。同一回答内比較を採用し、通常会話の音量非活動率は一覧保存のみで統計補正に使っていない。

## 得点との関係
出現を独立標本とせず被験者中央値と総合テスト点数のSpearman相関を算出。主要6比較をBH補正。補助解析も含む13比較の補正値もCSVに記載。ブートストラップは被験者を2000回復元抽出した探索的区間。参加者を1名ずつ除いた相関も保存した。補正済み指標のこれらの計算では全体中央値を固定し、再標本化ごとの再推定はしていないため、補正値推定の不確実性を全て含む区間ではない。分類器のLOPO評価ではない。

{markdown(stats.round(4))}

## 感度確認と限界
ポーズの音量閾値±3dB、語開始時刻±40ms、語長±80msで同じ相関を再計算。時刻の摂動は頑健性の一部確認であり、正しい境界を保証しない。減速比の感度解析では比較語時刻は固定している。回答全体の比較語を使う比率も補助的に計算。設定の中から有意な結果だけ選ばず全て報告する。
今回の知識指標は読解後の総合点であり、事前知識量・専門語別知識ではない。発音の正誤、イントネーションの正しさ、理解不足による言い直しは未評価。質問終了時刻は使っておらず回答開始潜時も今回測っていない。専門語を言わない人、ASRがうまく認識しない人の除外による偏りが残る。

## ファイル
term_local_features.csv：専門語の時刻・周辺比較語・3主要特徴・補正値。
participant_features.csv：被験者単位の集約値。
correlations_and_sensitivity.csv：相関・補正p値・感度分析。
transcript_and_coverage_audit.csv：全120回答の欠損状態・元文字起こしとASR・SHA256。
control_word_measurements.csv：比較語の読み・時刻・モーラ数。
normal_audio_inventory.csv：通常会話音声の確認結果。
listening_audit_30.csv：疑わしい境界・比較語不足の出現を優先した聴取監査候補。無作為標本ではない。
term_reading_dictionary.csv：今回固定した専門語の読み。

再実行：`./rakuten-env/bin/python 20261006/validate_local_term_fluency.py`
'''
    (OUT/'追加検証報告.md').write_text(report,encoding='utf-8');print(stats.round(4).to_string(index=False),flush=True)

if __name__=='__main__':main()
