"""従来120回答の0.15/0.35秒条件比較。学習・外部送信・既存結果の変更なし。"""
from pathlib import Path
import hashlib
import importlib.util
import json

import librosa
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'20261013/perovskite_gap035_verification'
SOURCE=ROOT/'20260911/extract_refined_fluency_features.py'
FEATURES={
    'internal_speech_ratio':'内部発話割合',
    'continuous_speech_mean_seconds':'連続発話時間',
    'internal_pause_mean_seconds':'平均ポーズ時間',
}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def table(headers, rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+
                     ['|'+'|'.join(map(str,r))+'|' for r in rows])

def save(d,name):
    d.to_csv(OUT/name,index=False,encoding='utf-8-sig')

def main():
    OUT.mkdir(exist_ok=True)
    spec=importlib.util.spec_from_file_location('old_extractor',SOURCE)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    oldpath=ROOT/'20260911/participant_level_revalidation/refined_fluency_features_120.csv'
    scorepath=ROOT/'score.csv'
    old=pd.read_csv(oldpath)
    scores=pd.read_csv(scorepath,encoding='cp932').rename(columns={'参加者ID':'participant_id','テスト点数':'score'})
    assert scores.participant_id.is_unique
    files=[ROOT/'audio_inputs'/f for f in old.audio_file]
    assert len(files)==120 and len(set(files))==120 and all(p.exists() for p in files)
    hashes={str(p):sha(p) for p in [*files,SOURCE,oldpath,scorepath]}
    rows=[]
    for i,(p,meta) in enumerate(zip(files,old.to_dict('records')),1):
        y,_=librosa.load(p,sr=mod.SR,mono=True)
        rms=librosa.feature.rms(y=y,frame_length=mod.FRAME,hop_length=mod.HOP,center=True)[0]
        db=20*np.log10(rms+1e-10)
        threshold=max(float(np.percentile(db,10)+.35*(np.percentile(db,90)-np.percentile(db,10))),float(db.max()-30))
        for gap in [.15,.35]:
            active=mod.clean_mask(db>threshold,min_speech=.10,fill_gap=gap)
            runs=mod.spans(active);assert runs,p
            first,last=runs[0][0],runs[-1][1]
            pauses=np.array([(e-s)*mod.HOP/mod.SR for s,e in mod.spans(~active) if s>first and e<last])
            lengths=np.array([(e-s)*mod.HOP/mod.SR for s,e in runs])
            span=(last-first)*mod.HOP/mod.SR
            rows.append(dict(response_id=meta['response_id'],participant_id=meta['participant_id'],
                question_id=meta['question_id'],gap_seconds=gap,threshold_db=threshold,
                internal_speech_ratio=max(0,1-pauses.sum()/span),
                continuous_speech_mean_seconds=float(lengths.mean()),
                internal_pause_mean_seconds=float(pauses.mean()) if len(pauses) else 0.,
                activity_count=len(runs),pause_count=len(pauses)))
        if i%10==0:print(f'再抽出 {i}/120',flush=True)
    d=pd.DataFrame(rows);save(d,'features_120_both_conditions.csv')
    a=d[d.gap_seconds.eq(.15)].set_index('response_id').loc[old.response_id]
    errors={f:float(np.max(abs(a[f].to_numpy()-old[f].to_numpy()))) for f in FEATURES}
    assert max(errors.values())<1e-6,errors
    corr=[];groups=[]
    for aggregation in ['mean','median']:
        g=d.groupby(['gap_seconds','participant_id'])[list(FEATURES)].agg(aggregation).reset_index()
        g=g.merge(scores[['participant_id','score']],on='participant_id',how='left',validate='many_to_one')
        assert g.score.notna().all() and len(g)==40
        g['aggregation']=aggregation;groups.append(g)
        for gap,h in g.groupby('gap_seconds'):
            assert len(h)==20
            for f,name in FEATURES.items():
                rho,p=spearmanr(h[f],h.score)
                corr.append(dict(aggregation=aggregation,gap_seconds=gap,feature=f,name=name,n=20,
                    spearman_rho=rho,p_unadjusted=p))
    c=pd.DataFrame(corr)
    # 主解析の3特徴×2条件の6検定を一つの検定群とする。中央値集約は参考解析。
    c['bh_q_six_tests_within_aggregation']=np.nan
    for agg,g in c.groupby('aggregation'):
        order=np.argsort(g.p_unadjusted.to_numpy());ps=g.p_unadjusted.to_numpy()[order]
        q=np.minimum.accumulate((ps*len(ps)/np.arange(1,len(ps)+1))[::-1])[::-1]
        c.loc[g.index.to_numpy()[order],'bh_q_six_tests_within_aggregation']=np.minimum(q,1)
    save(c,'score_correlations.csv');save(pd.concat(groups),'participant_features_20.csv')
    changes=[]
    x=d.pivot(index='response_id',columns='gap_seconds',values=list(FEATURES))
    for f,name in FEATURES.items():
        delta=x[f][.35]-x[f][.15]
        changes.append(dict(feature=f,name=name,changed_answers=int((abs(delta)>1e-9).sum()),
            median_value_015=x[f][.15].median(),median_value_035=x[f][.35].median(),
            median_paired_difference=delta.median(),min_difference=delta.min(),max_difference=delta.max()))
    save(pd.DataFrame(changes),'feature_value_changes.csv')
    # 全20名の平均集約について、参加者1名を除いた時の相関の方向も確認。
    omission=[]
    g=groups[0]
    for gap,h in g.groupby('gap_seconds'):
        for pid in h.participant_id:
            z=h[h.participant_id.ne(pid)]
            for f in FEATURES:
                rho,p=spearmanr(z[f],z.score)
                omission.append(dict(gap_seconds=gap,excluded=pid,feature=f,rho=rho))
    omit=pd.DataFrame(omission);save(omit,'leave_one_participant_out_correlations.csv')
    mainc=c[c.aggregation.eq('mean')].set_index(['feature','gap_seconds'])
    medc=c[c.aggregation.eq('median')].set_index(['feature','gap_seconds'])
    summary=[]
    for f,name in FEATURES.items():
        r1=mainc.loc[(f,.15)];r2=mainc.loc[(f,.35)]
        summary.append([name,f"{r1.spearman_rho:+.3f}",f"{r2.spearman_rho:+.3f}",
            '維持' if np.sign(r1.spearman_rho)==np.sign(r2.spearman_rho) else '反転',
            f"{r2.p_unadjusted:.4f}",f"{r2.bh_q_six_tests_within_aggregation:.4f}"])
    preserved=all(np.sign(mainc.loc[(f,.15)].spearman_rho)==np.sign(mainc.loc[(f,.35)].spearman_rho) for f in FEATURES)
    text=['# 従来ペロブスカイト120回答：0.35秒区切りでの再検証','',
        '## 結論','',
        ('3特徴すべてでテスト得点との相関の方向は維持された。' if preserved else '相関の方向が変化した特徴がある。')+
        'ただし特徴値自体は変化しており、相関の強さも同じではない。相関表を参照し、「変更しても完全に不変」とは表現しない。', '',
        '今回の実測値では、3特徴すべてで相関係数の絶対値は小さくなった。0.35秒への変更が従来データの関連を強めたわけではなく、この結果から0.35秒を最適と判断できない。', '',
        '0.35秒で揃えた従来データと今回の2名の結果は方向として一致する。ただし、従来の得点との被験者間相関と、今回の分野・知識条件間の差は別の比較であり、知識の因果効果や一般的な再現性の証明ではない。', '',
        '## 目的と条件','',
        '従来20名・120回答について、発話間の低音量区間を結合する閾値だけを0.15秒から0.35秒へ変更した。100ms未満の活動除去、16kHzモノラル、32ms窓・10ms刻み、適応的音量閾値は固定。0.35秒未満の間を発話区間に含めるので、発話割合とポーズ平均も同時に変わる。', '',
        '主解析は従来と同じく、各回答の特徴値を被験者ごとに6回答平均し、20名のテスト得点とのSpearman順位相関を計算した。120回答を独立な120人として扱っていない。参考として6回答中央値による相関も計算した。新実験は各条件6回答の中央値の比較であり、定義を揃えても比較設計・集約方法・資料閲覧条件は異なる。','',
        '## 主結果：6回答平均とテスト得点の相関','',
        table(['特徴','0.15秒：ρ','0.35秒：ρ','符号','0.35秒：p','0.35秒：BH補正q'],summary),'',
        'pは20名に基づく未補正の近似p値。qは主解析3特徴×2条件の6検定に対するBH補正。相関係数の大小を比較した記述であり、二つの相関の差が統計的に有意かは検定していない。既に繰り返した探索全体の多重性をこの補正で解消できるわけではない。','',
        '## 数値そのものの変化','',
        table(['特徴','変化した回答数','全120回答の中央値：0.15秒','同：0.35秒'],[
            [r['name'],f"{r['changed_answers']}/120",f"{r['median_value_015']:.4f}",f"{r['median_value_035']:.4f}"] for r in changes]),'',
        '内部発話割合は0～1、時間は秒。上表は特徴値の変化の説明であり、被験者単位の相関計算とは異なる集計。短いポーズを結合するとその長さも発話時間へ含まれ、残るポーズが長いものに偏るため、発話割合・連続発話時間・平均ポーズ時間は変化し得る。「傾向が維持」と「値が不変」は区別する。','',
        '## 参考：6回答中央値による相関','',
        table(['特徴','0.15秒：ρ','0.35秒：ρ'],[[name,f"{medc.loc[(f,.15)].spearman_rho:+.3f}",f"{medc.loc[(f,.35)].spearman_rho:+.3f}"] for f,name in FEATURES.items()]),'',
        '## 参加者1名ずつ除外した相関の安定性','',
        table(['特徴','0.35秒のρの範囲','正／負の回数'],[
            [name,f"{z.rho.min():+.3f}～{z.rho.max():+.3f}",f"{(z.rho>0).sum()}／{(z.rho<0).sum()}"]
            for f,name in FEATURES.items() for z in [omit[omit.gap_seconds.eq(.35)&omit.feature.eq(f)]]]),'',
        'これは19名ずつの記述的感度分析で、分類器のLOPO精度ではない。','',
        '## 検証範囲・再現性','',
        f'元の0.15秒結果を再現した。3特徴の最大絶対誤差：{errors}。入力の処理前後SHA-256一致を確認。',
        '元音声、score.csv、従来の抽出結果、分類器、進捗図表は変更していない。外部APIや音声アップロードはない。分類精度75%・80%の再現を意味せず、特徴選択と分類器再学習は対象外。聴取による区切りの正確性確認も今回の処理には含まない。','',
        '実行：`PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ./rakuten-env/bin/python 20261013/verify_perovskite_gap035.py`。出力CSVとprovenance.jsonを同じフォルダに保存。','']
    (OUT/'従来120回答_035秒条件検証.md').write_text('\n'.join(text),encoding='utf-8')
    assert all(sha(Path(p))==h for p,h in hashes.items())
    (OUT/'provenance.json').write_text(json.dumps(dict(inputs_sha256=hashes,
        script_sha256=sha(Path(__file__)),n_answers=120,n_participants=20,
        reproduced_max_abs_error=errors,inputs_unchanged=True),ensure_ascii=False,indent=2))
    print(c.to_string(index=False));print(pd.DataFrame(changes).to_string(index=False))

if __name__=='__main__':main()
