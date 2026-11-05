"""Audit completed experiments and build the user-facing synthesis."""
from common import *
from experiment import Experiment,paired_comparisons
from step3_evaluate import register
from reports import metric_table,md,write
from diagnostics import bh
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
import ast,hashlib,datetime

def main():
    for path in OUT.glob('*.py'):ast.parse(path.read_text())
    e=Experiment();register(e,True)
    checked={}
    qc=pd.read_csv(a.r.OUT/'source_hashes_private.csv')
    for row in qc.itertuples():assert a.m.sha256(Path(row.path))==row.sha256
    checked['original_audio_hashes_verified']=len(qc)
    source=ROOT/'20261022/onset_fluency_validation/private'
    manifest=pd.read_csv(source/'source_manifest.csv');ids=json.loads((source/'id_map.json').read_text())
    records=[]
    for row in manifest.itertuples():
        pid=ids[row.participant_id];record=json.loads((OUT/'step3/private_alignment'/f'{pid}_{row.question_id}.json').read_text())
        textpath=Path(row.answer_audio).with_suffix('.txt') if row.cohort=='old20' else ROOT/f'20261019/comprehension_models/transcriptions/session1/text/{row.participant_id}_{row.question_id}.txt'
        assert a.m.sha256(textpath)==record['text_sha256']
        assert a.m.sha256(Path(row.answer_audio))==record['audio_sha256']
        assert record['status']=='ok';records.append(record)
    checked['transcript_hashes_verified']=len(records)
    for stage,path in [('step2','step2/predictions.csv'),('step3','step3/evaluation/predictions.csv'),('step4','step4/predictions.csv')]:
        d=pd.read_csv(OUT/path)
        assert not d.duplicated(['scope','method','participant_id']).any()
        assert np.isfinite(d[['p_low','p_mid','p_high']]).all().all()
        assert np.allclose(d[['p_low','p_mid','p_high']].sum(1),1,atol=1e-7)
        assert (d.predicted.to_numpy()==LABELS[d[['p_low','p_mid','p_high']].to_numpy().argmax(1)]).all()
        for scope,n in [('old20_LOPO',20),('all28_LOPO',28),('old20_to_new8',8)]:
            assert (d[d.scope==scope].groupby('method').size()==n).all()
        checked[stage+'_prediction_rows']=len(d)
    # Rebuild EVERY stage4 training matrix to verify the NaN-mean cleanup did not alter inputs.
    audit=pd.read_csv(OUT/'step4/fold_audit.csv');views=dict(text=('relative_all','text'),audio_original=('relative_all','audio'),
        fusion_original=('relative_all','fusion'),fusion_extended=('separate_valid__both','fusion'))
    for row in audit.itertuples():
        train=row.train_ids.split(';');assert row.participant_id not in train and row.test_context_size==1
        rep,mode=views[row.view];x=e.inputs(train,rep,mode);v=[]
        for pid in train:
            block=x[e.g['who']==pid];count=np.isfinite(block).sum(0)
            v.append(np.divide(np.nansum(block,axis=0),count,out=np.full(block.shape[1],np.nan),where=count>0))
        xt=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),RobustScaler()).fit_transform(np.array(v))
        assert hashlib.sha256(xt.tobytes()).hexdigest()==row.train_array_sha256
    checked['stage4_training_matrices_reproduced']=len(audit)
    for stage in ['step2','step3/evaluation','step4']:
        spec=json.loads((OUT/stage/'protocol.json').read_text())
        for path,h in spec.get('source_hashes',{}).items():assert a.m.sha256(ROOT/path)==h
    p2=pd.read_csv(OUT/'step2/predictions.csv');p4=pd.read_csv(OUT/'step4/predictions.csv')
    means=[]
    for old,new in [('text','LR_text'),('fusion_relative_all','LR_fusion_original')]:
        left=p2[p2.method==old];right=p4[p4.method==new]
        z=left.merge(right,on=['scope','participant_id','cohort','truth'],suffixes=('_prob','_feature'),validate='one_to_one')
        z['before_method']=old;z['after_method']=new;z['change']=(z.predicted_feature==z.truth).astype(int)-(z.predicted_prob==z.truth).astype(int)
        means.append(z)
    save(pd.concat(means),OUT/'step4/aggregation_unit_changes.csv')
    audio_effect=[]
    for model in ['LR','TabICL']:
        z=p4[p4.method.isin([model+'_text',model+'_audio_original',model+'_fusion_original'])].copy()
        z['method']=z.method.replace({model+'_text':'text'})
        pairs=paired_comparisons(z);pairs['classifier']=model;audio_effect.append(pairs)
    save(bh(pd.concat(audio_effect,ignore_index=True),column='mcnemar_p'),OUT/'step4/within_classifier_audio_effect.csv')
    pair=pd.read_csv(OUT/'step4/paired_classifier_comparisons.csv')
    save(bh(pair,column='mcnemar_p'),OUT/'step4/paired_classifier_comparisons_with_bh.csv')
    # A single anonymous table helps avoid confusing aggregation choices or models.
    x=pd.concat([p2[(p2.scope=='old20_to_new8')&p2.method.isin(['text','fusion_relative_all'])],p4[p4.scope=='old20_to_new8']])
    save(x.pivot(index=['participant_id','truth'],columns='method',values='predicted').reset_index(),OUT/'step4/new8_models_side_by_side.csv')
    m2=pd.read_csv(OUT/'step2/metrics.csv');m3=pd.read_csv(OUT/'step3/evaluation/metrics.csv');m4=pd.read_csv(OUT/'step4/metrics.csv')
    write('実施結果_総括.md',f'''# 文献候補を順に試した結果

## 結論
4段階を実施した。**現在の候補では、追加8名に対して従来のテキスト単独6/8を上回る実用方式は確認できなかった。** ただし、音声3特徴に対するTabICLv2では同一入力のLRより中理解度を捉えやすくなり、従来の音声モデルとは違う補完候補が得られた。

## 対象と評価
旧20名120回答＋追加8名48回答、計28名168回答と基準音声28本。正解は従来のペーパーテスト得点由来の被験者低・中・高を維持した。同じ人の6回答を全て評価側に外す被験者LOPOと、旧20名で学習して追加8名へ適用する評価を区別した。

追加8名は低5・中3・高0で、全員低なら5/8になる。全対象は過去から分析済みで、今回の新方式の独立最終評価ではない。過去に選んだVADや3特徴の探索バイアスも残る。個別回答の内容ラベルや事前知識ラベルへ変更していない。

## 1．確率を混ぜるだけで救えるか
従来のテキストと音声の確率について、正解クラスが最大になる混合比率の区間を不等式で求めた。28名LOPOでは正解を知って各人別に割合を選ぶと24/28名が正解可能だったが、旧20→追加8名では最大6/8で、テキストで誤った2名は救済不能だった。これは診断であり、24名を正しく分類する運用モデルを作ったわけではない。特徴量統合82.1%の上限でもない。

## 2．基準音声を別列にする比較
既存LR・質問補正・6回答の加重平均を固定し、相対差、生値、比較可能な2特徴だけの差分/相対差、回答値と基準値の別入力を比較した。基準音声の冒頭待ち時間は誘発手順が対応していると確認できず、主たる別入力から除いた。

{metric_table(m2,['text','fusion_relative_all','fusion_raw','fusion_separate_valid','nested_fusion'])}

別入力は追加8名で4/8のまま、28名では23→15名へ低下した。基準値の係数を自由にすれば改善するという仮説は支持されなかった。相対差は非線形な比を含み、別列のLRは同じ比を自動的に再現するわけではない。どちらが本質的に正しいという証明でもない。

## 3．位置・リズムの新特徴を追加
Qwen3-ForcedAlignerとGiNZAでポーズ位置候補を作り、Bark振幅包絡からリズム4統計量を抽出した。原著CNNの再現ではなく低次元化した追加案である。位置3特徴は転記の構文・読みを使うので、純粋な音響のみとは区別する。

{metric_table(m3,['fusion_relative_all','fusion_relative_all__rhythm','fusion_relative_all__position','fusion_relative_all__both','nested_fusion'])}

固定追加も、追加するブロックを学習側だけで選ぶ方式も、従来統合を上回らなかった。位置の自動QC通過は旧77/120、追加33/48回答で、聴取で確認した正解区間ではない。未確認の対応誤差、欠測、特徴数増加、流暢性と理解度の違いが候補要因であり、どれが主因かは確定していない。

節内ポーズ頻度は旧群で点数との負相関ρ≈−.654だったが、21比較のBH補正q≈.05005で.05未満ではなかった。追加群も負方向（ρ≈−.472）だったが8名と少なく、p≈.237で関連の確かさは確認できなかった。方向の一致と、分類へ追加した際の改善は別である。

## 4．同じ被験者表でLRとTabICLv2を比較
ここだけは6回答の特徴を先に平均して1人1行とし、**両分類器へ同じ入力表**を渡した。従来の確率加重平均との単純な精度順位は付けない。

{metric_table(m4,['LR_text','TabICL_text','LR_audio_original','TabICL_audio_original','LR_fusion_original','TabICL_fusion_original','LR_fusion_extended','TabICL_fusion_extended'])}

音声3特徴の同一入力では、28名の正解21→23名、中理解度Recall 2/9→6/9となった。一方、低の正解は12→10名へ減った。個人別には5名改善・3名悪化で、正確McNemar p≈.727、安定した優越性は未確認である。追加8名も4→5名にとどまった。

統合ではTabICLの方が悪く、28名22→18名、追加8名6→4名だった。モデルを複雑にすれば融合も改善するわけではなかった。

LRで集約単位だけを変えると、追加8名の統合は確率加重平均4名から特徴先平均6名へ改善したが、28名は23→22名となった。従来のテキスト確率加重平均も追加8名で6名正解しているので、現状の最良テキスト基準を超えたわけではない。

## 5．新しい音声モデルなら、混合の余地は変わるか
TabICL音声モデルは、従来テキストが誤った中理解度2名を正しく判定した。一方、元のテキストが正しかった別の人を誤った。新しい確率で診断し直すと、追加8名全員に個別の正解可能区間があった。ただし**これは8/8の自動分類を達成したという意味ではない**。

旧20名のOOF予測だけで共通の混合比率を選ぶと音声25%となり、追加8名は5/8で、テキスト単独6/8を下回った。この融合は8名とも低判定となり、多数派基準と同じで中を救えていない。また、全8名の正解可能区間に共通部分はなく、今回の2つの確率に同じ一つの割合を適用して全員を正解させることはできなかった。この補足は結果を見て発想した探索であり、独立確認ではない。課題は、単なる音声情報の有無だけでなく、どの人のどのモデルを信頼できるかにも残る。

## 研究として言えること

- 従来の固定確率では、追加8名の誤分類2名を比率変更だけで救えないと確認した。
- 基準を別入力にする方法、位置・リズム特徴の追加は、今回の固定条件では改善しなかった。
- 同じ音声3特徴でも分類器により中理解度の識別が変わり、TabICL音声単独には有望な結果があった。ただし全体の安定した優越性や統合での改善は未確認。
- 特徴を先に集約すると追加8名の統合が改善したが、現状のテキスト単独を超えていない。
- 新8名のデータが悪いと判明したわけではない。測定可能性、群への適用、モデルの判断の違いを区別する必要がある。

## 次に進めるなら
候補を増やし続けず、①従来テキスト確率加重平均、②特徴先平均LR統合、③TabICL音声単独を比較候補として明示する。音声で救える/悪化する例があるため、TabICLを使った融合を検討する場合も、割合や切替の決定を学習側に閉じる。最後には条件を固定して未使用参加者で確認する。

ポーズ位置特徴は現在そのまま採用せず、転記・語時刻・節境界をラベルを伏せて点検する。発声待ち時間は切り出し先頭からの近似であり、資料提示後5秒間の思考過程を復元したわけではない。今ある音声だけで説明計画と想起困難を直接確定はできない。

## 詳細・再実行

1. `01_確率融合の限界診断.md`
2. `02_基準音声別入力の比較.md`
3. `03_ポーズ位置と発話リズムの検証.md`
4. `04_TabICLv2比較.md`

全段階のCSV、予測確率、選択条件、分割監査、モデル重みrevision、図表PNG/PDFを保存した。`README.md`に実行方法、`validation_summary.json`に最終監査結果を記録する。既存の本番モデルへ自動反映していない。
''')
    checked.update(all_stages_complete=True,original_model_outputs_reproduced=True,
        external_audio_or_text_inference=False,independent_new_participants=False,
        completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    dump(checked,OUT/'validation_summary.json');log('FINAL AUDIT PASSED');print(json.dumps(checked,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
