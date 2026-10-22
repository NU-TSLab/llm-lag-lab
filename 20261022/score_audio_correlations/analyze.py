"""被験者平均による相関・置換検定。既存入力・モデルは変更しない。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from scipy.stats import rankdata,pearsonr
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261019/comprehension_models'))
from model_utils import AUDIO,relative,transform,sha256
B=99999;BOOT=10000;SEED=20261022
NAMES=dict(zip(AUDIO,['回答開始潜時','内部発話割合','連続発話時間']))
paths=[ROOT/'20261019/comprehension_models/artifacts/training_features_120.csv',ROOT/'20261022/audio_inference_8/predictions/extracted_features.csv',ROOT/'score.csv',ROOT/'20261019/comprehension_models/input_audio/score.csv',ROOT/'20261019/comprehension_models/artifacts/audio_model.joblib']
hashes={str(p):sha256(p) for p in paths}
old=pd.read_csv(paths[0]);new=pd.read_csv(paths[1]);scores=[pd.read_csv(paths[2],encoding='cp932'),pd.read_csv(paths[3],encoding='utf-8-sig')]
model=joblib.load(paths[4]);pieces=[]
assert set(old.participant_id).isdisjoint(new.participant_id)
for frame,score,cohort,n in [(old,scores[0],'旧20名',20),(new,scores[1],'新8名',8)]:
    assert len(frame)==n*6 and frame.participant_id.nunique()==n
    assert frame.groupby('participant_id').question_id.apply(lambda q:set(q)==set('q'+str(i) for i in range(1,7))).all()
    assert np.isfinite(frame[AUDIO].to_numpy()).all()
    assert frame.groupby('participant_id')[['normal_'+f for f in AUDIO]].nunique().eq(1).all().all()
    frame=frame.copy();rel=relative(frame,model['preprocessor']['speaker_floors'])
    corrected=transform(frame,model['preprocessor'],'audio')
    for j,f in enumerate(AUDIO):frame['relative_'+f]=rel[:,j];frame['question_corrected_'+f]=corrected[:,j]
    cols=AUDIO+['relative_'+f for f in AUDIO]+['question_corrected_'+f for f in AUDIO]
    agg=frame.groupby('participant_id')[cols].mean().reset_index()
    for f in AUDIO:
        diff=agg['relative_'+f]-agg['question_corrected_'+f]
        assert np.ptp(diff)<1e-10
    score=score.rename(columns={'参加者ID':'participant_id','テスト点数':'test_score','クラスタ':'true_label'})
    agg=agg.merge(score[['participant_id','test_score','true_label']],on='participant_id',validate='one_to_one')
    assert len(agg)==n and agg.test_score.notna().all()
    agg['cohort']=cohort;pieces.append(agg)
allp=pd.concat(pieces,ignore_index=True);allp.to_csv(OUT/'participant_means_28.csv',index=False,encoding='utf-8-sig')

def centered(x):return x-x.mean()
def corr(x,y):
    x=centered(x);y=centered(y)
    return float(x@y/np.sqrt((x@x)*(y@y)))
def perm_test(x,y,rng,strata=None):
    x=centered(x);y=centered(y);den=np.sqrt((x@x)*(y@y));observed=(x@y)/den
    count=0
    for start in range(0,B,1000):
        m=min(1000,B-start)
        if strata is None:
            perm=np.argsort(rng.random((m,len(y))),axis=1);yp=y[perm]
        else:
            yp=np.tile(y,(m,1))
            for group in np.unique(strata):
                idx=np.flatnonzero(strata==group)
                order=np.argsort(rng.random((m,len(idx))),axis=1)
                yp[:,idx]=y[idx[order]]
        vals=yp@x/den;count+=int((np.abs(vals)>=abs(observed)-1e-12).sum())
    return float(observed),(count+1)/(B+1)
def boot_ci(x,y,rng,strata=None):
    if strata is None:idx=rng.integers(0,len(x),(BOOT,len(x)))
    else:
        idx=np.concatenate([rng.choice(np.flatnonzero(strata==g),(BOOT,int((strata==g).sum())),replace=True) for g in np.unique(strata)],axis=1)
    xx=rankdata(x[idx],axis=1);yy=rankdata(y[idx],axis=1)
    xx-=xx.mean(axis=1,keepdims=True);yy-=yy.mean(axis=1,keepdims=True)
    den=np.sqrt((xx*xx).sum(axis=1)*(yy*yy).sum(axis=1));good=den>0
    vals=(xx[good]*yy[good]).sum(axis=1)/den[good]
    lo,hi=np.quantile(vals,[.025,.975]);return float(lo),float(hi),int((~good).sum())
def bh(p):
    p=np.asarray(p);o=np.argsort(p);v=p[o]*len(p)/np.arange(1,len(p)+1)
    q=np.minimum.accumulate(v[::-1])[::-1].clip(0,1);out=np.empty_like(q);out[o]=q;return out
rows=[];rng=np.random.default_rng(SEED)
for name,d in [('旧20名',pieces[0]),('新8名',pieces[1]),('合計28名',allp)]:
    for kind,prefix in [('元の特徴値',''),('基準音声相対差','relative_')]:
        for f in AUDIO:
            x=d.test_score.to_numpy(float);y=d[prefix+f].to_numpy(float)
            rho,p=perm_test(rankdata(x),rankdata(y),rng)
            lo,hi,bad=boot_ci(x,y,rng,d.cohort.to_numpy() if len(d)==28 else None)
            pr,pp=pearsonr(x,y)
            rows.append(dict(cohort=name,n=len(d),representation=kind,feature=f,feature_ja=NAMES[f],spearman_rho=rho,permutation_p=p,ci95_low=lo,ci95_high=hi,bootstrap_invalid=bad,pearson_r=float(pr),pearson_p=float(pp)))
            print(name,kind,NAMES[f],round(rho,4),p,flush=True)
r=pd.DataFrame(rows);r['bh_q_18tests']=bh(r.permutation_p);r['pearson_bh_q_18tests']=bh(r.pearson_p)
r.to_csv(OUT/'correlation_tests.csv',index=False,encoding='utf-8-sig')
# 28名の群間差による見かけの相関を点検する補助解析。
partial=[];group=allp.cohort.to_numpy()
for kind,prefix in [('元の特徴値',''),('基準音声相対差','relative_')]:
    for f in AUDIO:
        x=rankdata(allp.test_score);y=rankdata(allp[prefix+f])
        for g in np.unique(group):
            idx=group==g;x[idx]-=x[idx].mean();y[idx]-=y[idx].mean()
        rho,p=perm_test(x,y,rng,strata=group)
        partial.append(dict(representation=kind,feature=f,feature_ja=NAMES[f],cohort_adjusted_rank_correlation=rho,stratified_permutation_p=p))
part=pd.DataFrame(partial);part['bh_q_6tests']=bh(part.stratified_permutation_p)
part.to_csv(OUT/'pooled_cohort_adjusted_tests.csv',index=False,encoding='utf-8-sig')
assert all(sha256(p)==h for p,h in hashes.items())
audit=dict(seed=SEED,permutations=B,bootstrap=BOOT,aggregation='各人6回答の算術平均',primary='両側Spearman順位相関・得点の被験者間置換',bh_family='3群×2表現×3特徴=18検定',pooled_bootstrap='群内復元抽出で20:8維持',input_sha256=hashes,speaker_floors=model['preprocessor']['speaker_floors'],independence='ID非重複は確認。旧20名と新8名が実際に別人物であることが推測統計の前提。')
(OUT/'analysis_metadata.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
def table(headers,rs):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,row))+' |' for row in rs])
text=''
for kind in r.representation.unique():
    text+='\n## '+kind+'\n\n'+table(['対象','特徴','ρ','95%区間','置換p','補正q'],[[z.cohort,z.feature_ja,f'{z.spearman_rho:.3f}',f'[{z.ci95_low:.3f}, {z.ci95_high:.3f}]',f'{z.permutation_p:.5f}',f'{z.bh_q_18tests:.5f}'] for _,z in r[r.representation.eq(kind)].iterrows()])+'\n'
text+='\n## 合計28名：収集群の差を調整した補助解析\n\n'+table(['表現','特徴','調整後順位相関','群内置換p','補正q'],[[z.representation,z.feature_ja,f'{z.cohort_adjusted_rank_correlation:.3f}',f'{z.stratified_permutation_p:.5f}',f'{z.bh_q_6tests:.5f}'] for _,z in part.iterrows()])+'\n'
md='''# 得点と音声特徴の相関：旧20名・新8名・合計28名

## 方法と解釈

対象は現在のモデルの3特徴（回答開始潜時、内部発話割合、連続発話時間）。保存済み音声抽出値を使用。各被験者の6回答を算術平均し、得点と対応させた。回答120件・48件・168件を独立標本とせず、nは20・8・28とした。予測確率や正解ラベルの低中高ではなく、テストの実得点との相関である。

主解析は単調な関連を調べるSpearman順位相関。順位の同値は平均順位とした。両側の被験者間置換検定（99,999回、+1補正）で、得点と特徴の対応が無関係という帰無仮説を検定した。小標本と得点の同値を考慮して漸近p値だけに依存しない。3群×2表現×3特徴の18検定を一つの族としてBenjamini–Hochberg法でFDR補正し、q<0.05を基準とする。群が重複するため検定は独立ではなく、探索的な多重比較調整である。

95%区間は被験者単位の10,000回パーセンタイル・ブートストラップ。28名は群内抽出で20:8を維持。特徴・得点が全て同値になる反復は除外し件数をCSVへ記録。特に8名では区間が不安定で、厳密な小標本信頼区間とは限らない。参考としてPearson相関と両側p値・別族18検定のBH補正もCSVに保存した。正規性を仮定するPearsonは補助扱い。

基準音声相対差は `(回答−同じ人の基準音声)/(abs(基準音声)+安定化定数)`。保存モデルの旧20名由来の定数を全群に固定し、各回答を補正後に平均した。得点は補正に用いていない。各人が同じ6問を1回ずつ回答しているため、固定した質問別中央値を引いてから平均しても、全員から同じ定数を引くだけになり相関は変わらないことを確認した。

回答開始潜時は質問終了からではなく録音開始からの近似値。連続発話時間は0.15秒未満の間を結合する保存モデルの定義。基準音声補正は個人差の完全な除去を保証しない。
''' + text + '''
## 結果の要約と考察

1. 元の特徴値では、旧20名の内部発話割合ρ=0.687（q=0.0080）、連続発話時間ρ=0.651（q=0.0118）に正相関が残った。回答開始潜時ρ=0.429はq=0.1002で有意ではなかった。
2. 新8名では3特徴とも有意でなく、内部発話割合はρ=-0.166と旧20名と逆方向の標本相関だった。8名の得点範囲は28～52、旧20名は8～84であり、得点の幅が狭いこと・人数の少なさ・発話の違いなどが関係を見えにくくした可能性がある。どれが原因かは未確定。
3. 合計28名では内部発話割合ρ=0.482（q=0.0246）、連続発話時間ρ=0.587（q=0.0080）に正相関が残った。回答開始潜時は未補正p=0.0391だが多重検定補正q=0.0704で有意ではない。
4. 基準音声相対差では旧20名の3特徴すべてが有意だったが、新8名はすべて有意でなかった。合計28名では回答開始潜時と連続発話時間が有意だった。基準補正によって新8名でも関連が再現したとは言えない。
5. 群の違いを調整した補助解析でも、元の内部発話割合・連続発話時間の正相関は残った。しかし旧20名が合計標本の大半を占め、旧20名は特徴選択にも使用済みである。28名の有意性だけを独立した再現証拠とは扱わない。
6. したがって、「旧データでは得点との関連があるが、新8名ではまだ再現性を確認できていない」が現段階の結論である。相関の有無・強さと、低中高を正しく分ける分類性能は別の検証事項である。

## 統計上・研究上の注意

- 有意な正相関は高得点者ほど値が大きい傾向、負相関は値が小さい傾向を意味する。因果関係や分類精度の保証ではない。
- p/qが0.05以上でも「関係がない」と証明したことにはならない。特に8名は得点の種類が少なく、検出力が低い。
- 旧20名は特徴選択に使用済みなので、その有意性は選択バイアスを含む探索結果。今回の18検定の補正では過去の全探索分までは補正できない。新8名が独立に収集された別人なら、そちらが再現性の重要な確認となる。
- 28名を合わせると、群の得点・収録条件の違いによる見かけの相関が生じ得る。補助解析では全28名の得点順位・特徴順位から群ごとの平均順位を引き、その残差相関を計算した。置換は群内だけで実施し、6検定を別族としてBH補正した。
- 20名で有意、8名で非有意というだけでは、2群の相関の差が有意とは言えない。本解析は群間の相関差そのものの検定ではない。
- IDの重複がないことは確認したが、別IDの同一人物が含まれるなら独立性を満たさない。その場合は対応関係を使った再解析が必要。
- 音声特徴と得点のみを用いるため、前回発見した専門語彙スコアの不安定さは本解析の入力に含まれない。

## 保存ファイル

- participant_means_28.csv：28名の得点・被験者平均特徴
- correlation_tests.csv：全18条件のSpearman・Pearson・p・q・区間
- pooled_cohort_adjusted_tests.csv：群差調整後の補助解析
- analysis_metadata.json：設定・入力ハッシュ
'''
(OUT/'得点と音声特徴_相関と統計検定.md').write_text(md,encoding='utf-8')
print(r[['cohort','representation','feature_ja','spearman_rho','permutation_p','bh_q_18tests']].to_string(index=False))
