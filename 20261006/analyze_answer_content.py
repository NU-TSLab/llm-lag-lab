from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from term_speech_analysis import markdown

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent/'answer_content_validation'
LABEL={0:'不正解・無回答',1:'部分正解',2:'正解'}
FEATURES=['pause_seconds','seconds_per_mora','slowdown_ratio']
def save(d,n):d.to_csv(OUT/n,index=False,encoding='utf-8-sig')
def bh(p):
    p=np.asarray(p);v=np.full(len(p),np.nan);i=np.flatnonzero(np.isfinite(p));i=i[np.argsort(p[i])]
    v[i]=np.minimum(1,np.minimum.accumulate((p[i]*len(i)/np.arange(1,len(i)+1))[::-1])[::-1]);return v
def association(d,f,label,seed=20261006):
    z=d[['participant_id','question_id',label,f]].dropna().copy()
    x=z[label].to_numpy(float);y=z[f].to_numpy(float)
    # Speaker and question fixed effects. Outcome is the audio feature.
    controls=pd.get_dummies(z[['participant_id','question_id']],drop_first=True,dtype=float)
    Z=np.column_stack([np.ones(len(z)),controls]);pinv=np.linalg.pinv(Z)
    xr=x-Z@(pinv@x);yr=y-Z@(pinv@y);den=xr@xr
    rho=float(spearmanr(x,y).statistic) if len(set(x))>1 else np.nan
    if den<1e-9 or len(z)-np.linalg.matrix_rank(Z)-1<2:
        return {'feature':f,'n_answers':len(z),'n_participants':z.participant_id.nunique(),'rho_descriptive':rho,'adjusted_slope':np.nan,'wild_cluster_p':np.nan}
    beta=float(xr@yr/den);_,grp=np.unique(z.participant_id,return_inverse=True)
    rng=np.random.default_rng(seed);signs=rng.choice([-1,1],size=(9999,len(set(grp))))
    # Restricted wild cluster bootstrap, Rademacher signs per participant.
    draws=(signs[:,grp]*yr)@xr/den
    p=(1+np.count_nonzero(abs(draws)>=abs(beta)))/10000
    return {'feature':f,'n_answers':len(z),'n_participants':z.participant_id.nunique(),'rho_descriptive':rho,'adjusted_slope':beta,'wild_cluster_p':p,'residual_df':len(z)-np.linalg.matrix_rank(Z)-1,'label_residual_sum_squares':den}

def main():
    r=pd.read_csv(OUT/'manual_ratings.tsv',sep='\t').rename(columns={'score':'content_score'})
    files={p.stem:p for p in (ROOT/'audio_inputs').glob('*_q[1-6].txt')}
    assert len(r)==120 and set(r.response_id)==set(files) and r.response_id.is_unique
    assert r.content_score.isin([0,1,2]).all() and r.alt_score.isin([0,1,2]).all()
    r['participant_id']=r.response_id.str.rsplit('_',n=1).str[0];r['question_id']=r.response_id.str.rsplit('_',n=1).str[1]
    r['label']=r.content_score.map(LABEL);r['answer_text']=r.response_id.map(lambda v:files[v].read_text(encoding='utf-8-sig').strip())
    r['text_sha256']=r.response_id.map(lambda v:hashlib.sha256(files[v].read_bytes()).hexdigest())
    r['rater']='AI暫定評価・人間未監査'
    save(r,'answer_ratings_120.csv');save(r[r.review==1],'human_review_needed.csv')
    e=pd.read_csv(ROOT/'20261006/local_term_fluency_validation/term_local_features.csv')
    a=e.groupby('response_id')[FEATURES].median().reset_index()
    count=e.groupby('response_id').size().rename('eligible_term_occurrences')
    d=r.merge(a,on='response_id',how='left',validate='one_to_one').merge(count,on='response_id',how='left')
    d['has_term_measurement']=d.seconds_per_mora.notna();d['has_local_controls']=d.slowdown_ratio.notna()
    save(d,'ratings_audio_joined_120.csv')
    distribution=pd.crosstab(r.question_id,r.label).reindex(columns=list(LABEL.values()),fill_value=0).reset_index();save(distribution,'question_label_counts.csv')
    coverage=d.groupby('label').agg(total=('response_id','size'),term_available=('has_term_measurement','sum'),local_comparison_available=('has_local_controls','sum')).reset_index();save(coverage,'measurement_coverage_by_label.csv')
    med=d.groupby('label')[FEATURES].median().reset_index();save(med,'audio_medians_by_label.csv')
    stats=pd.DataFrame([association(d,f,'content_score') for f in FEATURES]);stats['bh_q']=bh(stats.wild_cluster_p);save(stats,'audio_label_associations.csv')
    alt=pd.DataFrame([association(d,f,'alt_score') for f in FEATURES]);alt['bh_q']=bh(alt.wild_cluster_p);save(alt,'alternative_rating_sensitivity.csv')
    perq=[]
    for q,z in d.groupby('question_id'):
        for f in FEATURES:
            zz=z[['content_score',f]].dropna();v=zz.content_score.nunique()>1 and zz[f].nunique()>1 and len(zz)>=4
            perq.append({'question_id':q,'feature':f,'n':len(zz),'rho_descriptive':spearmanr(zz.content_score,zz[f]).statistic if v else np.nan})
    save(pd.DataFrame(perq),'within_question_descriptive_correlations.csv')
    # Only after completing the answer ratings, compare aggregate content scores to paper totals.
    paper=pd.read_csv(ROOT/'score.csv',encoding='cp932').rename(columns={'参加者ID':'participant_id','テスト点数':'paper_score','クラスタ':'paper_label'})
    people=r.groupby('participant_id').agg(content_total=('content_score','sum'),correct=('content_score',lambda x:(x==2).sum()),partial=('content_score',lambda x:(x==1).sum()),incorrect=('content_score',lambda x:(x==0).sum())).reset_index().merge(paper,on='participant_id',validate='one_to_one')
    save(people,'participant_content_and_paper.csv');rho,p=spearmanr(people.content_total,people.paper_score)
    provenance={'reference_pdf':'1_reading_material (1).pdf','pdf_sha256':hashlib.sha256((ROOT/'1_reading_material (1).pdf').read_bytes()).hexdigest(),'ratings_sha256':hashlib.sha256((OUT/'manual_ratings.tsv').read_bytes()).hexdigest(),'n_ratings':len(r),'review_count':int(r.review.sum()),'participant_total_paper_spearman':float(rho),'participant_total_paper_p':float(p),'notes':'AIによる読解後回答内容評価。過去分析結果への完全な盲検ではない。音声値・総合点を採点規則に使わず、採点を保存してから結合。'}
    (OUT/'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2))
    sections=['# 回答内容の3段階評価と音声特徴の関係',
      '## 結論の要約\n120回答は不正解・無回答57、部分正解36、正解27となった。専門語直前ポーズと秒/モーラには、話者・質問を調整した明確な関連がなかった。周辺語に対する減速比は、内容点が高いほど小さい方向の差が出たが（傾き−0.460、未補正p=0.0235）、3比較補正後q=0.0705で有意水準0.05を満たさない。別評価では傾き−0.060、p=0.8091となり、採点判断に敏感だった。したがって「正確に答えられる人ほど専門語で減速しにくい」という仮説の候補は残るが、現時点で音声と理解度の関係を確認できたとは言えない。',
      '## 評価の位置づけ\n資料2ページと回答テキスト120件を読み、AIが0=不正解・無回答、1=部分正解、2=正解として評価した。各回答の理由はanswer_ratings_120.csvにある。これは回答の内容正確性であり、被験者の理解度・事前知識の確定ラベルではない。人間による独立採点は未実施。ルーブリックは回答閲覧後に具体化しており事前登録ではない。過去の音声結果は既知なので完全盲検とは称さないが、採点に流暢性・音声値・総合点を用いていない。',
      '## 採点基準\n詳細は採点基準.md。q2の熱だけで発電する表現とq3の発電層という問題文の不正確さに注意して採点。q1は光吸収と変換効率を区別、q5は電圧掃引方向と電流方向を区別した。フィラー・自信のなさ・回答の短さ自体は減点しない。',
      '## 各質問の内訳\n'+markdown(distribution),
      f'\n確認推奨は{int(r.review.sum())}回答。q5で正解がない場合も、採点基準を緩めてクラス数を揃えない。判定境界の曖昧な例の別評価はalt_scoreに記録し、その全てを同時採用した感度分析を併記。',
      '## 音声データとの結合と対象の偏り\n'+markdown(coverage),
      '測定対象なしは欠損のまま保持した。無回答が多い群ほど専門語が検出されず、音声測定できた回答だけを分析すると選択の偏りが生じる。結果を120回答全体へそのまま一般化しない。音声は前回の単語時刻による暫定値で、MFA・聴取監査は未実施。',
      '減速比があるのは不正解57件のうち6件（10.5%）、部分正解36件のうち12件（33.3%）、正解27件のうち14件（51.9%）だった。正確な回答ほど測定対象に残る偏りが大きい。専門語を使わない回答を音声的に流暢とみなしたり、欠損を0で埋めてはいけない。',
      '## 内容ラベル別の音声中央値\n'+markdown(med.round(4)),
      '## 主要分析\n1回答に複数の語がある場合は中央値に集約。被験者と質問の固定効果を入れ、内容点が1段階上がったときの音声指標の差（adjusted_slope）を推定。負値は正確な回答ほど短い/速い方向。rho_descriptiveは未補正の順位相関で、質問・話者の交絡を含み、単独で検定結論に使わない。帰無モデル残差を被験者単位で符号反転する制限付きwild cluster bootstrap（9999回）で近似p値を求め、3指標をBH補正。小標本であり厳密な無作為化検定・因果効果ではない。\n'+markdown(stats.round(5)),
      '## 別評価による感度分析\n'+markdown(alt.round(5)),
      '別評価の採用は得点を良く見せるためではなく、AIの採点境界に結果が依存するかの確認。これも人間の合意採点の代わりにはならない。',
      f'## ペーパーテストとの補助比較\n6回答の内容得点合計（0～12点）とペーパーテスト総合点は、20名でSpearman ρ={rho:.3f}、p={p:.4g}。これは口頭回答の内容とテスト総合点の関連で、音声特徴の有効性やAI採点の正しさを証明するものではない。',
      '## 留意点\n同一回答の正誤であり、用語自体の知識を直接判定したわけではない。正解できない原因には記憶・設問解釈・表現もある。特にq5では厳密な定義を要求したため評価が低く、採点基準と問題の難しさの影響が大きい。専門語検出の欠損、読みの近似、ASR時刻の誤差も残る。関連の有無を確定する前に確認推奨回答の人間監査と音声境界確認が必要。分類器の学習や分類精度検証は今回は実施していない。',
      '## 再現と保存\n実行：./rakuten-env/bin/python 20261006/analyze_answer_content.py。音声を外部送信せず、元資料・文字起こし・既存ラベルを変更していない。CSVには回答全文・判定・理由・確認要否を含めた。']
    (OUT/'回答内容評価と音声解析_報告.md').write_text('\n\n'.join(sections),encoding='utf-8')
    print(distribution.to_string(index=False));print(coverage.to_string(index=False));print(stats.to_string(index=False));print(alt.to_string(index=False));print('paper',rho,p)

if __name__=='__main__':main()
