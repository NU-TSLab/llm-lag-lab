from study import *
from datetime import datetime,timezone,timedelta
import ast,re,importlib.metadata as metadata

def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+['| '+' | '.join(map(str,r))+' |' for r in rows])

def main():
    repeat=pd.read_csv(OUT/'repeated/summary.csv');validation=json.loads((OUT/'repeated/validation.json').read_text());nrepeat=validation['completed_repeats']
    protected=pd.read_csv(OUT/'protected_before.csv');after=[]
    for r in protected.itertuples():
        current=sha(r.path);assert current==r.sha256,r.path;after.append(dict(path=r.path,sha256=current,unchanged=True))
    csv_new('verification/protected_after.csv',after)
    # Check saved participant probabilities, splits, source counts, and mathematical controls.
    checks=[]
    for name,keys in [('aggregation/predictions.csv',['scope','family','method','calibrated','participant_id']),('unit/predictions.csv',['scope','stage','family','representation','participant_id']),('pooling/predictions.csv',['scope','family','method','participant_id']),('scaler/predictions.csv',['scope','stage','family','participant_id'])]:
        f=pd.read_csv(OUT/name);assert not f.duplicated(keys).any();assert np.allclose(f[['p_low','p_mid','p_high']].sum(1),1);checks.append(dict(check=name,rows=len(f),passed=True))
    for p in HERE.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    for name in ['aggregation/choices.csv','unit/choices.csv']:
        f=pd.read_csv(OUT/name);assert all(not(set(a.split(';'))&set(b.split(';'))) for a,b in zip(f.train_people,f.test_people))
    csv_new('verification/structural_checks.csv',checks)
    trace=pd.read_csv(OUT/'trace/stage_metrics.csv');units=pd.read_csv(OUT/'unit/metrics.csv');cal=pd.read_csv(OUT/'aggregation/metrics.csv');lp=pd.read_csv(OUT/'feasibility/summary.csv');external=pd.read_csv(OUT/'external_subsets/paired_benchmarks.csv');unitcv=pd.read_csv(OUT/'unit_repeated/summary.csv')
    stage_names={'A_confidence_probability':'① 回答学習・確率を確信度加重平均','B_uniform_probability':'② 同じモデル・確率を均等平均','C_uniform_linear_score':'③ 同じモデル・線形スコアを均等平均','D_train_person_mean_answer_scale':'④ 人平均で学習・回答側の尺度化','E_train_person_mean_person_scale':'⑤ 人平均で学習・人平均側の尺度化'}
    trace_rows=[]
    for stage,label in stage_names.items():
        values=[]
        for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
            r=trace[(trace.stage==stage)&(trace.scope==scope)].iloc[0];values.append(f'{r.correct}/{r.n}名（{100*r.accuracy:.1f}%）')
        trace_rows.append([label]+values)
    assert [int(trace[(trace.stage==s)&(trace.scope=='old20_to_new8')].correct.iloc[0]) for s in stage_names]==[4,4,5,5,6]
    contribution=pd.read_csv(OUT/'trace/P025_raw_coordinate_contributions.csv');con=[]
    for model,label in [('answer_center_answer_scale','回答単位の尺度化を維持'),('person_center_person_scale','参加者平均で尺度化')]:
        z=contribution[contribution.model==model].set_index('feature').logit_contribution
        con.append([label,f'{z[["sentence","vocabulary","intercept"]].sum():+.4f}',f'{z[["relative_onset","relative_run","relative_ratio"]].sum():+.4f}',f'{z.sum():+.4f}'])
    unit_rows=[]
    for family,label in [('text','テキスト2値'),('fusion','テキスト＋音声')]:
        for rep,rlabel in [('answer_confidence','回答確率を加重平均'),('person_mean','特徴を先に平均'),('person_median','特徴を先に中央値')]:
            counts=[]
            for scope in ['all28_LOPO','old20_to_new8']:
                r=units[(units.scope==scope)&(units.stage=='nested')&(units.family==family)&(units.representation==rep)].iloc[0];counts.append(f'{r.correct}/{r.n}')
            unit_rows.append([label,rlabel]+counts)
    cal_rows=[]
    for scope,label in [('all28_LOPO','28名LOPO'),('old20_to_new8','旧20名→追加8名')]:
        z=cal[(cal.scope==scope)&(cal.family=='fusion')];a0=z[(z.method=='confidence')&~z.calibrated].iloc[0];a1=z[z.method=='post_person_temperature'].iloc[0]
        cal_rows.append([label,f'{a0.nll:.3f} → {a1.nll:.3f}',f'{a0.brier:.3f} → {a1.brier:.3f}',f'{a0.correct}/{a0.n} → {a1.correct}/{a1.n}'])
    lp_rows=[]
    for fam,label in [('text','テキスト2値'),('audio','音声3特徴'),('fusion','テキスト＋音声'),('fusion_activity','さらに活動量S')]:
        part=lp[(lp.scope=='old20_to_new8')&(lp.family==fam)].set_index('constraint');lp_rows.append([label,int(part.loc['unrestricted','baseline_correct']),int(part.loc['unrestricted','oracle_possible']),int(part.loc['cap025','oracle_possible'])])
    repeated_rows=[]
    for scope,label in [('all28','28名'),('old20','旧20名')]:
        z=repeat[repeat.scope==scope]
        for fam,method,rlabel in [('text','confidence','テキスト・従来重み'),('text','selected','テキスト・学習側選択'),('fusion','confidence','統合・従来重み'),('fusion','uniform','統合・均等平均'),('fusion','selected','統合・学習側選択'),('choose_text_or_fusion','selected','テキスト／統合も学習側選択')]:
            r=z[(z.family==fam)&(z.method==method)].iloc[0];repeated_rows.append([label,rlabel,f'{100*r.accuracy_mean:.1f}%',f'{100*r.accuracy_sd:.1f}ポイント',f'{r.f1_mean:.3f}'])
    def repeat_mean(scope,method):
        return 100*float(repeat[(repeat.scope==scope)&(repeat.family=='fusion')&(repeat.method==method)].accuracy_mean.iloc[0])
    missing=pd.read_csv(OUT/'missing_answer/metrics.csv');missing_rows=[]
    for method,label in [('confidence','回答確率の確信度加重平均'),('mean_logits','線形スコアの均等平均'),('person_mean','特徴を先に平均')]:
        z=missing[(missing.scope=='old20_to_new8')&(missing.family=='fusion')&(missing.method==method)].set_index('absent_question')
        missing_rows.append([label]+[f'{int(z.loc[q,"correct"])}/8' for q in ['none','q1','q2','q3','q4','q5','q6']])
    now=datetime.now(timezone.utc);start=datetime.fromisoformat(os.environ.get('FOLLOWUP_STARTED_UTC','2026-11-09T10:25:26+00:00'));elapsed=(now-start).total_seconds()/60;jst=timezone(timedelta(hours=9))
    text=f'''# 追加約1時間：推定単位・確率校正・回答集約の不足検証

開始：{start.astimezone(jst):%Y-%m-%d %H:%M:%S} JST。報告書作成：{now.astimezone(jst):%H:%M:%S} JST。開始からの経過約{elapsed:.1f}分（待機・中断を含み、連続作業時間ではない）。長時間反復処理の実計測は{validation['elapsed_seconds']/60:.1f}分で、事前指定の終了時刻に従って停止した。

## 結論

不足していた「同じ分類器で入力単位を変える比較」「確率校正・重み制限」「重み変更で救済できる限界」「尺度化変更の寄与」を追加した。

**平均のタイミングと尺度化で追加8名の統合を4/8名から6/8名へ戻せたが、元のテキスト単独6/8名を上回らなかった。** 同じ設定を固定すると28名LOPOは23/28名から21/28名へ低下した。学習側でCも選ぶ比較では23/28名から20/28名となった。前者は固定設定の分解、後者は設定選択込みの別評価である。

回復した2名も元のテキストで既に正解していた人であり、音声が新たにテキストの誤りを救った結果ではない。人間による採点・発話時刻の確認と、未使用参加者での最終評価は今回も完了していない。

## 1．なぜ追加したか／共通条件

前回の参加者平均入力はRidge回帰による得点予測だったため、単位の効果とモデル・目的変数の効果が混ざっていた。また、P012の一回答に55.6%の重みが集まる誤りを発見したが、実際に重みを抑えれば改善するかは十分比較していなかった。

今回は主目的を**既存の被験者得点ラベルP**に固定し、既存5特徴（文章難易度・語彙難易度・音声3特徴）と多クラスロジスティック回帰を再利用した。VADや音声・文字起こし・正式ラベルは変えていない。補助条件だけ活動量Sを使用した。AI内容ラベルQを新しい正式正解にはしていない。回答ごとのモデル確率も、その回答の正誤Qではなく、その特徴から個人の得点クラスPを推定した確率である。

評価は旧20名LOPO、全28名LOPO、旧20名学習→追加8名を分離した。評価者の6回答は学習・補正統計・設定選択・校正から全除外した。追加8名は既に何度も見た診断群で、未使用の最終評価ではない。

追加8名は低5名・中3名・高0名で、高理解度への性能は評価できない。「全員を低」とする記述的な基準でも5/8名となるため、6/8名を十分な汎化性能と断定しない。Macro-F1は全方式で低・中・高の3ラベルを指定して算出した。同じ群内の方式比較には使うが、クラス構成が違う旧群・追加群の数値を同じ難しさの精度として並べない。

LOPOでは除外者が変わると学習者も変わり、選ばれる設定が変わる場合がある。除外者自身の正解に合わせた調整ではない。旧20名→追加8名では、8名全員に共通の学習モデル・温度・集約条件を適用した。

### 共通の入力と前処理（今回変えなかった部分）

テキスト入力は既存の文章難易度・専門語彙難易度の2値で、回答の意味的な正誤を直接入力したものではない。音声3特徴は、切出し音声の先頭からの発声待ち時間、平均連続発話時間、内部発話割合である。既存のEnergy-VADキャッシュを再利用した。32ms RMS窓・10ms刻み、閾値 `max(q10＋0.425×(q90−q10), 最大値−25dB)＋1dB`、80ms未満の短い活動の除去、200ms未満の間の結合を維持した。録音内の相対音量であり、絶対音圧のdBではない。今回、新たな雑音除去を加えたわけではない。

音声値xは同じ人の基準音声bに対する `(x−b)/(|b|＋ε)` へ変換した。εは学習側の基準値絶対中央値の10%と0.001の大きい方。質問差を抑えるため学習側の質問別中央値を差し引き、欠測の学習側中央値補完とRobustScalerを使った。補助条件の活動量Sは結合前の検出活動時間（秒）を合計し、`log(1＋S)` と質問別中心化を施したもので、「正しく説明した時間」ではない。

質問提示後の最初の5秒を切り落とした実験なので、発声待ち時間を質問終了からの真の回答開始潜時や知識検索時間と呼ばない。フィラー・呼吸・笑いを全音声で正しく識別できたとも主張しない。測定を変えず、まず集約と学習の影響を切り分けた検証である。

## 2．入力単位・平均位置・尺度化を一つずつ分離した

**目的・方法**：同じ5特徴・同じLRを使い、(1)回答確率の重み、(2)確率化前後の平均、(3)学習行の単位、(4)RobustScalerの学習単位を順に変えた。下表は全段階C=.1・balanced固定である。

{table(['変更段階','旧20名LOPO','28名LOPO','旧20名→追加8名'],trace_rows)}

参加者1行にすると学習行数が6分の1になるため、単なる正則化強度の違いで比較しないよう、参加者行の損失重みを6とした。同じ特徴を6行複製したLRとの計算一致を確認した。独立した人数が6倍になったという意味ではない。

③は既存の回答学習モデルの線形スコアを平均する。線形性により、同じ尺度変換後の特徴を平均して同じ学習済み分類器へ入れる計算と一致する。④は同じ回答側の尺度を使い、参加者平均の入力で係数を学習し直す。⑤だけは尺度も参加者平均分布で学習し直した。

ここで線形スコアは `z＝係数×特徴＋切片`、確率への変換はsoftmaxである。②は `平均(softmax(z))`、③は `softmax(平均(z))`。softmaxは非線形なので、この二つは一般には一致しない。新たな音声特徴を入れなくても、この順序だけで判定が変わり得る。

追加群では②は変化せず、③でP012を救済した。④は正解人数を増やさず、⑤でP025が低から中へ変わった。**「参加者の特徴をまとめたから一律に良くなった」とは言えず、平均位置と尺度化の影響を分ける必要がある。**

![段階比較](figures/図1_推定単位と尺度化_段階比較.png)

### C・クラス重みも学習側で選んだ比較

C={{.03,.1,.3,1}}×class_weight={{balanced,なし}}を、各学習側の被験者LOPOで選んだ。選択順はMacro-F1、Balanced Accuracy、Accuracy、固定の列挙順。

{table(['入力','推定単位','28名LOPO','旧20名→追加8名'],unit_rows)}

参加者平均の同じ単位ではテキスト5/8名に対し統合6/8名だが、従来のテキスト6/8名と比べると同数である。比較対象を弱くして音声の優位性を主張しない。さらに入力単位自体を学習側で選び直すと、統合は旧20名で従来の回答集約が選ばれ、追加8名は4/8名だった。新8名を見て平均方式へ変更した結果を独立評価とは呼ばない。

### 一回答への依存：推論時の欠落ストレス

**目的・方法**：6回答平均の回復が一部の質問へ依存しないかを見るため、q1〜q6をそれぞれ一つずつ欠落させた。モデル・補正・尺度化は元の6回答で学習した状態に固定し、推論時の5回答だけを集約した。5回答で学習し直した検証ではなく、欠落時の感度である。

{table(['統合方式','6回答','q1欠落','q2欠落','q3欠落','q4欠落','q5欠落','q6欠落'],missing_rows)}

特徴平均方式の6/8名は、q3欠落では4/8名、q5欠落では5/8名となった。元の確信度集約も3〜5/8名に変わった。**平均に変えるだけで一回答への依存が解消するわけではない。** 全条件を報告し、追加8名の正解率を見て除く質問を選んでいない。

![一回答欠落](figures/図6_推論時の一回答欠落_感度比較.png)

## 3．P025は、どの計算変更で正解へ戻ったか

**目的・方法**：⑤の回復が音声情報の追加によるのか確認するため、元の補正特徴座標へLR係数を戻し、中対低のlogit差を厳密に分解した。切片と各項の和がモデルのスコア差に一致することを確認した。

{table(['尺度化','テキスト項＋切片','音声3項','中−低の合計'],con)}

負なら低、正なら中を支持する向きである（この例の最終判定も低→中）。合計差の増加約0.3135のうち、テキスト項＋切片の変化は約0.2708、音声項の変化は約0.0427だった。同じ元座標の0を参照点としたモデル内の分解であり、心理的な因果効果ではない。

RobustScalerは各特徴を `(値−学習側中央値)/学習側IQR` に変換する。参加者平均へ変えるとIQRも変わる。元座標の係数をβ、尺度をsとすると、標準化後の係数はβsとなり、L2正則化の罰則も `(βs)²` に変わる。このため尺度の変更は、どの特徴の係数を抑えるかにも影響する。今回、中心だけを変えた対照では判定が変わらないことも確認した。尺度化による回復を、音声に新しい知識情報が見つかった結果と解釈しない。

文章難易度の尺度は0.580から0.249、語彙難易度は1.075から0.470へ変わっていた。L2正則化は尺度に依存するため、同じCでも項目間の実質的な重み付けが変わる。中心だけを変えて尺度を固定した対照では、今回のクラス判定は変わらなかった。

この回復を「音声が新しい理解度情報を捉えた」と説明するのは不適切である。主にモデル内の重み再配分を確認した結果である。

## 4．短い回答の確信度を抑えると改善するか

**目的・方法**：従来の最大確率と2番目の差を使う重みに加え、均等平均、各回答の上限1/3・1/4、確率の中央値を比較した。全6回答を残し、正解を知ってから回答を削除していない。補助的な音声方式には、活動量1秒／2秒を上限とする連続重みも比較した。

P012ではq2の重みを55.6%から25%まで減らしても高判定のままだった。q2以外の不明表現を含むq3・q5も高と推定されており、不明表現のある3回答の合計重みは70.5%から50.0%程度までしか減らなかった。均等平均でも高だった。一方、線形スコアを平均すると低へ変わった。

したがって、過大な1回答の重みは問題の一部だが、**複数回答の誤った確率と、確率を平均する非線形な処理も関係していた。** 上限25%や均等平均は、追加8名の統合の正解人数も個人別の正誤も従来と変えなかった。

![重みの影響](figures/図2_P012_重み制限と判定.png)

## 5．確率を校正すれば分類も改善するか

**目的・方法**：確信度の強さが正答率に合わない可能性を見るため、温度校正 `softmax(log(p)/T)` を使用した。Tは.25〜4の範囲で、学習側OOF予測のNLLを最小にする値とした。集約方式の内側選択時にも、校正器はその内側学習者だけのさらにOOFから学習し、内側評価者の正解を使っていない。

「各回答を校正してから集約」と「集約後の参加者確率を校正」を分けた。後者は正のTで最大クラスが変わらないため、分類精度は理論上変わらない。確認も行った。確率の品質はNLL・多クラスBrierで別に評価し、5区間ECEは少数例の記述量として扱った。

{table(['統合モデル','NLL（小さいほど良い）','Brier（小さいほど良い）','正解人数'],cal_rows)}

参加者の最終確率の校正は、28名LOPOで確率の品質を改善したが、追加8名では悪化した。回答確率の校正でも、従来統合の追加8名4/8名は改善しなかった。校正は新しい知識情報を増やす処理ではなく、旧群で学んだ確信度の調整が新群でも合う保証もない。

![確率校正](figures/図3_確率校正_目的の違い.png)

## 6．重みを変えるだけで、残る誤りを直せるか

**目的・方法**：学習済み6回答の確率を固定し、正解を使った診断専用の線形計画法で、正解確率が他クラスを上回る重みが存在するかを求めた。重み非負・合計1、上限なし／各回答上限1/3／1/4を比較した。

{table(['入力','従来の正解人数','自由な重みの診断上限','上限25%の診断上限'],lp_rows)}

従来統合では、追加8名のうちP002の中判定は、どの非負重み付き確率平均でも厳密な最大にはできなかった。活動量追加モデルではP002・P022の2名が同じ状態であり、自由な重みにしても診断上限は現在の6名だった。

**正解を使う上限なので、7/8名を実現した推定精度として発表しない。** この結果は固定した確率の加重平均に限る。線形スコア平均や別モデル、新しい特徴まで不可能だと証明したものではない。少なくとも、同じ確率の融合比率を細かく探索するだけでは解けない誤りを特定できた。

不可能例は、元の統合のP002、活動量追加後のP002・P022である。この3例は6回答すべてで「中」の確率が「低」を下回っており、非負の回答重みをどう付けても平均後に中が低を上回らない。最大最小差の線形計画法に加え、分離を示す別の線形計画法でも負の上界（順に−0.0591、−0.2619、−0.0796）を確認した。計算と各回答の実確率は `feasibility/separation_certificates.csv` と `feasibility/impossible_answer_probabilities.csv` に保存した。

## 7．学習者が少し変わっても改善するか

### 旧20名から2名を除く全190通り

**目的・方法**：常に追加8名を学習外に保ち、旧20名から2名を除く190通りの18名で、前処理・LR・校正・集約選択をやり直した。最良の除外組を選んでいない。

統合の学習側集約選択は、従来テキストの確信度集約と比べ、190通り中182通りで悪化、0通りで改善だった。活動量追加の選択方式は、同じテキスト基準に対して27通り改善・27通り悪化・136通り同数で、平均精度差は0だった。

テキスト側も集約選択させた弱い基準と比べると音声が良く見える場合があったが、固定された強い従来テキストには上乗せできなかった。重複する190通りを独立な190実験として検定していない。

### 参加者4分割による分割感度

固定C=.1の校正・集約選択について、旧20名と28名のそれぞれを参加者4分割し、{nrepeat}回、学習側の集約選択と校正学習から再実行した。この反復では両入力を基本5集約×校正有無にそろえ、活動量を使う補助重みは含めなかった。停止は事前の時刻／反復上限で決め、結果の良さで止めていない。追加群も混ざる28名内分割と、旧群から追加群への転用は別である。

{table(['対象','方法','平均Accuracy','分割によるSD','平均Macro-F1'],repeated_rows)}

同じ人を繰り返し使っており、分割SDや反復の勝率を未知参加者への信頼区間・成功確率とは扱わない。

28名内4分割では従来統合の平均Accuracyは{repeat_mean('all28','confidence'):.1f}%、学習側で集約を選ぶと{repeat_mean('all28','selected'):.1f}%で、候補を増やして選べば必ず改善するわけではなかった。旧20名内でも{repeat_mean('old20','confidence'):.1f}%と{repeat_mean('old20','selected'):.1f}%だった。この内部検証で統合がテキストを上回ることと、旧群で学習して追加群を判定すると音声が上乗せにならないことは両立する。追加8名の原音が悪いと判明したわけではなく、学習群から別群への転用と、同じ群を含む内部評価の違いが残っている。

![反復分割](figures/図5_反復分割_従来テキストとの差.png)

別に、入力単位比較では30回の参加者4分割＋学習側3分割によるC選択を行った。28名の平均Accuracyは、回答確率集約の統合71.5%、特徴平均の統合72.1%だった。一方、旧20名では80.8%と72.2%で、平均入力が常に良いわけではなかった。これは学習側の人数・分割手順もLOPOとは異なる感度分析である。

## 8．今回埋められた不足と、残る不足

### 今回、具体的に確認できた点

- 同じLRで入力単位を変えた比較を行い、平均入力が追加群の一部を修正する一方、旧群／全体の精度を下げる条件もあると確認した。
- 重み上限だけではP012の誤りが直らず、確率化前後の平均と複数回答の誤確率も関係していた。
- P025の回復は尺度化によるテキスト項・切片の変化が大きく、音声の新情報の獲得とは言えなかった。
- 最終確率の校正は分類のargmaxを変えず、確率品質の改善も群を越えて再現しない場合があった。
- 同じ予測確率の重みをいくら変えても正解クラスへ到達できない例を線形計画法で特定した。

### まだ不足しており、私だけでは確定できない点

1. **AI内容採点の人間確認とASRの照合。** 前回作成した28件の監査セットは未記入のまま。今回も人間の正解を捏造していない。
2. **実際の言語的発声・内容開始の基準時刻。** 息・笑い・物音との区別、5秒切出し後の起点を含めた確認が必要。
3. **音声が理解・想起・説明計画のどれを反映するか。** 今回は分類器の計算理由を明確化したのであって、心理原因を直接測定した実験ではない。
4. **未使用参加者での固定仕様評価。** 追加8名は既に参照済みで、今回の6/8名を独立の再現成功とは呼べない。

次は上の1・2を優先し、主目的Pと補助内容評価Qを固定する。現在の同じ確率の重みだけをさらに探索しても解けないケースがあるため、まず正解と測定を確定し、意味的な内容情報や別入力が必要なのかを検討する。現時点で「残りは最終評価だけ」とは判断しない。

## 9．保存・再現・原本保護

原音・ラベル・既存コード・前回の全成果物を含む{len(after)}ファイルについて、作業開始時のSHA-256と終了時の一致を確認した。既存ファイルの編集・上書き・削除・移動・改名を行っていない。新規出力も同名ファイルがあれば停止する。

主な出力は `aggregation/`、`unit/`、`scaler/`、`pooling/`、`trace/`、`feasibility/`、`external_subsets/`、`repeated/`、`unit_repeated/`、`paired/`、`cases/`。図はPNG・PDF・SVGを保存した。既存仮想環境のCPU計算だけを使い、API推論・DB接続・パッケージ導入・新しい人のデータ生成はしていない。

`aggregation/predictions.csv`のmethod=selectedは一つの選択手順を集計する表示である。実際に校正が採用されたかはselected_calibrationとchoices.csvを参照する。selected行のcalibrated=Trueという集計タグを、すべての分割で校正した意味に読み替えない。
'''
    for link in re.findall(r'!\[[^]]*\]\(([^)]+)\)',text):assert (OUT/link).is_file(),link
    md_new('追加1時間_検証報告.md',text)
    md_new('要約.md',f'''# 追加検証の要点

- 同じLRで平均位置・学習単位・尺度化を切り分け、統合の追加8名は4→4→5→5→6名となった。ただし6名は従来テキストと同数。28名LOPOでは同じ固定設定で23→21名となり、全体改善ではない。
- P012は重みを55.6%から25%へ抑えても直らず、線形スコアを平均したときに直った。P025は尺度化変更でテキスト項＋切片の寄与が変わって直った。新しい音声理解情報を得た証拠とは言えない。
- 確率校正は28名でNLLを改善したが追加8名で悪化し、最終確率の校正は分類そのものを変えなかった。
- 正解を使った診断でも、活動量追加モデルの2名は同じ確率の加重平均だけでは救済不可能だった。比率の探索だけでは解けない誤りがある。
- {nrepeat}回の参加者分割と、旧群2名除外の190通りも確認した。いずれも同じ人の再利用で、独立実験の回数ではない。

残る優先作業は、人間による内容採点・ASR確認、発声時刻／非言語音の測定確認、その後の未使用参加者での固定仕様評価。

原本と前回成果を含む{len(after)}ファイルのハッシュ一致を確認。詳細は[検証報告](追加1時間_検証報告.md)を参照。
''')
    env={name:metadata.version(name) for name in ['numpy','pandas','scikit-learn','scipy','matplotlib']}
    json_new('final_validation.json',dict(start_utc=start.isoformat(),report_utc=now.isoformat(),elapsed_minutes=elapsed,protected_files_unchanged=len(after),repeated_splits=nrepeat,environment=env,
      scripts_parse=True,probabilities_and_participant_units_checked=True,strict_nested_calibration=True,oracle_diagnostic_not_adopted=True,independent_final_evaluation=False))
    print('Reports written',round(elapsed,1),'minutes; unchanged',len(after),flush=True)
if __name__=='__main__':main()
