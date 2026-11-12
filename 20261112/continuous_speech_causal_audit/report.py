from analyze import *
os.environ['MPLCONFIGDIR']=str(OUT/'runtime_cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})


def main():
    person=pd.read_csv(OUT/'participant_values.csv');r=pd.read_csv(OUT/'participant_adjusted_associations.csv')
    q=pd.read_csv(OUT/'within_person_answer_associations_corrected.csv')
    corr=pd.read_csv(OUT/'score_correlations.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,5.3))
    for group,label,c in [('old20','旧20名','#246d91'),('new8','追加8名','#d18852')]:
        z=person[person.cohort==group];axes[0].scatter(z.paper_score,z.speech_mean,label=label,c=c,s=45)
    axes[0].set(xlabel='正式ペーパーテスト得点（点）',ylabel='6回答の平均連続発話時間の平均（秒）',title='被験者間では得点と関連（28名）');axes[0].legend()
    labels=['得点のみ','＋収集群','＋通常会話の発話時間','＋回答文字数（感度分析）']
    zz=r[r.scope=='all28'].reset_index(drop=True)
    for i,z in zz.iterrows():
        val=z.predicted_percent_change_per10points;lo=100*np.expm1(z.bootstrap_low);hi=100*np.expm1(z.bootstrap_high)
        axes[1].errorbar(val,i,xerr=[[val-lo],[hi-val]],fmt='o',color='#246d91',capsize=4)
    axes[1].set_yticks(range(4),labels,fontsize=9);axes[1].invert_yaxis();axes[1].axvline(0,color='gray',ls='--')
    axes[1].set(xlabel='得点が10点高い人の発話時間の推定差（%）',title='調整後も正の関連が残る')
    fig.suptitle('平均連続発話時間の調整済み関連：因果効果ではない',fontsize=14)
    fig.text(.5,.015,'右：対数線形回帰、被験者ブートストラップ3,000回の95%区間。\n同じ28名での探索的分析。横断的関連であり、知識への介入や因果の証明ではない。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.94),w_pad=2)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'調整済み関連_因果ではない.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    rows=[]
    for z in zz.itertuples():
        rows.append(f'|{labels[list(zz.model).index(z.model)]}|＋{z.predicted_percent_change_per10points:.1f}%|{100*np.expm1(z.bootstrap_low):+.1f}～{100*np.expm1(z.bootstrap_high):+.1f}%|{z.p:.6f}|')
    qr=[]
    for z,label in zip(q.itertuples(),['個人差・設問差を調整','さらに文字数を調整']):
        qr.append(f'|{label}|{z.predicted_percent_change_per_oral_level:+.1f}%|{100*np.expm1(z.bootstrap_low):+.1f}～{100*np.expm1(z.bootstrap_high):+.1f}%|{z.p:.3f}|')
    text='''# 平均連続発話時間と理解度：因果関係の識別可能性と調整済み関連

実施日：2026年11月12日。既存28名・168回答を用いた観測データの追加分析。因果効果を推定したと装う分析は行っていない。元データ・ラベル・モデル・過去結果は変更しない。

## 概要

### 何を明らかにしたかったか

平均連続発話時間と理解度の関連が、普段の話し方・回答量・設問の違いで説明されるだけなのか、そして「理解が深いから連続して話せる」という因果的説明まで可能かを確認した。

### 手法と実施内容

1. 正式な筆記得点と各人6回答の平均連続発話時間の平均を用い、被験者間のSpearman相関を再計算した。
2. 目的変数を平均連続発話時間の対数とする重回帰を行い、得点／10を説明変数として、旧群・追加群、通常会話時の平均連続発話時間の対数を順に調整した。回答文字数のlog(1＋文字数)も加えたが、これは因果的な交絡調整とは限らないため感度分析として分けた。
3. 回答単位ではAI暫定内容採点（低0・中1・高2）を使い、個人固定効果と設問固定効果を入れ、同じ人の回答間で関連があるか確認した。
4. HC3頑健標準誤差、被験者クラスタ頑健標準誤差、被験者単位ブートストラップ3,000回を用いた。28名を168人として扱わない。
5. 過去の知識あり／なし2名の実験について、因果識別上の交絡が解消されているかも点検した。

### 結果

被験者間の得点との関連は、通常会話の話し方を考慮しても残った。しかし、同じ人の回答を比較した内容採点との関連は明確ではなかった。知識・理解に対する無作為介入や、十分な交絡情報は存在せず、因果関係は確定できなかった。

### 分かったこと

現在支持できるのは「総合筆記得点と平均連続発話時間の関連は、今回測った通常会話の特徴だけでは説明されきらない」という範囲である。「知識が増えると発話時間が延びる」「長く話させると理解が増す」「音声が心理的理解を直接測る」という主張は、まだできない。

## 1．因果の向きと識別上の問題

研究目的に合う主な問いは「知識・理解の向上 → 平均連続発話時間の変化」であり、分類モデルが実行する「音声 → 得点クラスの予測」とは別である。また「平均連続発話時間を強制的に延ばす → 理解が向上する」という逆向きの介入とも別である。

仮説的な因果関係には、知識だけでなく、普段の流暢性、記憶、説明構成能力、緊張、設問難易度等が関わる。既存データでは、筆記得点は理解・知識の代理指標であり、無作為に割り当てた処置ではない。これらの未測定要因を全て調整できたとは確認できない。

観測データから因果効果を解釈するには、明確な介入と識別仮定が必要である。本件でその仮定を満たせないことは、[Hernánの因果推論研究の説明](https://hsph.harvard.edu/profile/miguel-hernan/)および[Hernán・Robinsの観測データによる因果効果推定の原著](https://jech.bmj.com/content/60/7/578)が説明する、観測結果と因果推論の区別に対応する。因果推論用ソフトを使えば自動的に解決する問題ではない。

## 2．被験者間の関連：28名

音声は既存の探索済みEnergy-VAD設定から得た平均連続発話時間を再利用した。各音声内の活動区間長の平均を求め、さらに6回答で平均した。通常会話の同特徴は共変量として扱い、単純に引いたり割ったりはしていない。

正式得点を使用した相関は、旧20名ρ=0.724、追加8名ρ=0.932、全28名ρ=0.702。旧報告との差は、正式得点の一部記録を照合したことによる。群ごとの相関は記述的な結果で、今回新たに独立収集した結果ではない。

以下は「得点が10点高い別の人」を比較した対数線形回帰の推定差であり、「同じ人に学習させ10点上げた効果」ではない。

|モデル|推定差|被験者ブートストラップ95%区間|HC3・t検定p|
|---|---:|---:|---:|
'''+ '\n'.join(rows)+'''

群・通常会話を調整しても正の関連は残った。ただし、未測定の交絡、測定誤差、特徴・検出条件の事後探索は除去されていない。p値は探索的な参考値で、多重比較や過去の条件探索を補正した因果の証拠ではない。

追加8名だけでは通常の頑健t検定とブートストラップ区間で結論が揃わない箇所があった。人数が8名と少なく得点範囲も狭いため、この区間を確定的な有意性の根拠には使わない。全28名の調整モデルを中心に解釈する。

## 3．同じ人の回答間の関連：168回答・28名

同じ人の筆記総得点は6回答全てで一定である。個人固定効果で個人差を完全に吸収すると、その得点変数も消える。実際、個人内平均との差は全て0だった。従って「総得点の効果を個人固定効果で識別する」ことは、このデータでは不可能である。

代わりに、各回答の内容採点と発話時間の関連を調べた。人の固定効果を個人内中心化で吸収し、設問ダミーも入れた線形回帰。クラスタ頑健標準誤差は、吸収した28人分のパラメータも有限標本補正に含めた。対数発話時間の係数を、内容採点が1段階高い場合の百分率へ変換した。

|モデル|内容採点1段階当たり推定差|被験者ブートストラップ95%区間|クラスタ頑健p|
|---|---:|---:|---:|
'''+ '\n'.join(qr)+'''

両区間とも0を含み、今回の方法では明確な関連を確認できなかった。「全く関連しない」という証明ではなく、AI暫定採点の誤差や少人数の影響もある。0・1・2点を等間隔とした線形モデルの制約もある。

また、内容採点や文字数は知識の影響を受ける中間変数・結果変数である可能性がある。これらを調整した係数を、知識から発話への総因果効果・直接因果効果と解釈してはいけない。本文の「調整後」は統計的条件付き関連という意味である。

## 4．知識あり／なし2名の既存実験で因果を言えるか

同じ人の知識あり分野となし分野を比較した実験は、個人差の影響を減らす補助的証拠になる。しかし、知識あり／なしで資料テーマも設問も違い、知識条件が分野と重なっている。2名に知識量を無作為割付した実験ではない。既存の測定定義では傾向の向きが被験者や分割条件で変わるため、都合のよい設定だけで結論しない。

従って、この2名の比較からも、知識だけを変えた効果を分野・設問の違いと切り離して推定することはできない。

## 5．今回の結果から書ける文章

> 平均連続発話時間と筆記得点の関連について，収集群と通常会話時の発話傾向を調整した重回帰分析を行った．調整後も正の関連が認められ，現データでは総合得点の予測指標となる可能性が示された．一方，同一被験者内の回答内容との関連は明確でなく，知識・理解が発話時間を変化させる因果関係は確認できなかった．

「理解度に大きく起因する」と断定する文章は、今回の追加分析後も使用しない。相関、予測への寄与、知識の因果効果の三つは区別する。

## 6．因果に近づくための追加実験案

主に推定したい効果は「知識を高める学習介入が、その後の平均連続発話時間を変えるか」である。

1. 同程度の難易度で独立した複数の小テーマを準備し、事前知識テストで確認する。
2. 各人のテーマを、追加解説・練習を行う条件と、時間・発話練習量をそろえた対照条件へ無作為割付する。テーマと介入、順序を参加者間でカウンターバランスする。単なる待機対照だけでは発話練習の効果と混ざる。
3. 介入前後で等価な別設問による知識テストと口頭説明を収集する。同じ設問の繰返し暗記、読み上げと説明の混同を避ける。資料閲覧の可否、質問提示から発話依頼までの時間を統一し、時刻を記録する。
4. VAD・発話の定義・主要特徴を結果を見ず固定する。音声の確認者と内容採点者は条件を知らない状態で評価する。
5. 主解析は介入割付による発話時間の前後差と、対照条件の前後差の差を、被験者・テーマ差を考慮して比較する。学習前の値と、介入・時点の交互作用を含む反復測定モデル等を事前に決める。知識テストの改善も別に確認する。
6. 理解増加が媒介したとまで言うには、介入の緊張・練習・回答量への直接作用を検討し、媒介分析の追加仮定が必要。無作為化でまず示せるのは学習介入の効果であって、潜在的理解度そのものの純粋な効果ではない。

必要人数は、検出したい発話時間差と個人内のばらつきから事前に設計する。既存2名や今回28名の最高値だけから、人数を十分と断定しない。今回の作業では新しい参加者への介入・データ収集は実施していない。

## 出力と再実行

- [調整済み関連の図](調整済み関連_因果ではない.png)（同名PDF・SVGあり）
- [被験者間の回帰結果](participant_adjusted_associations.csv)
- [同一人内・設問調整の結果](within_person_answer_associations_corrected.csv)
- [相関](score_correlations.csv)、[匿名特徴データ](answer_values_anonymous.csv)、[点検](validation.json)
- 新規スクリプト：analyze.py、report.py。既存処理は読み取り再利用。追加ライブラリのインストールやDB・LLMへの問い合わせなし。

実行はプロジェクト直下から `./rakuten-env/bin/python -B 20261112/continuous_speech_causal_audit/analyze.py`、次いで同フォルダのreport.py。既存出力は排他作成で保護するため、再実行する際は新しい出力フォルダを用意し、OUTを適切に設定する。NumPyの最小二乗とSciPyのt分布を用い、statsmodelsは環境にないため使用していない。最初の未補正回答回帰CSVは経緯保存用であり、正式に参照するのは吸収自由度を補正した`within_person_answer_associations_corrected.csv`である。回帰係数・ブートストラップは同じで、有限標本補正後の標準誤差とp値を採用した。
'''
    md_new('因果関係の識別可能性と追加分析_報告.md',text)
    # Check the within transformation against full person-dummy regression.
    f=pd.read_csv(OUT/'answer_values_anonymous.csv');groups=f.participant_id.to_numpy()
    D=pd.get_dummies(f.participant_id,dtype=float).to_numpy();Q=pd.get_dummies(f.question_id,drop_first=True,dtype=float).to_numpy()
    yy=np.log(f.speech_mean.to_numpy());X=np.c_[D,f.oral_score.to_numpy(),Q]
    b=np.linalg.lstsq(X,yy,rcond=None)[0];inv=np.linalg.inv(X.T@X);res=yy-X@b
    sc=np.array([X[groups==g].T@res[groups==g] for g in np.unique(groups)])
    cov=inv@sc.T@sc@inv*(28/27)*((len(f)-1)/(len(f)-X.shape[1]))
    expected=q[q.model=='person_question_FE'].iloc[0]
    assert np.isclose(b[28],expected.coefficient_log_per_oral_level)
    assert np.isclose(np.sqrt(cov[28,28]),expected.cluster_robust_se)
    json_new('validation_fixed_effects.json',dict(full_dummy_and_absorbed_coefficient_match=True,cluster_se_match=True,
        absorbed_parameters=28,all_source_files_unchanged=True,causal_claim_not_identified=True))
    print('Report, figure and full-dummy fixed-effect validation completed.')


if __name__=='__main__':main()
