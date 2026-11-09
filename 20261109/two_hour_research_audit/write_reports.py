"""Final report assembler. Run only after the two time-bounded null experiments finish."""
from common import *
from datetime import datetime,timezone,timedelta
import importlib.metadata as metadata
import ast,re

START=datetime.fromisoformat(os.environ.get('AUDIT_STARTED_UTC','2026-11-09T08:11:53+00:00'))
CODE=Path(__file__).resolve().parent

def null_text(answer,person):
    lines=['**目的・方法**：偶然でも同等の成績が出るかを見るため、旧群／追加群の中で参加者単位に正解を置換した。Pでは個人の三分類、Qでは6回答の内容ラベルの組を一括置換した。Qの設問別・群別のクラス数と個人内6回答の依存を保った。各反復で被験者LOPOと、学習側LOPOによるC・クラス重み選択をやり直した。','',
      '停止は先に定めた上限回数または時刻で決め、p値や精度を見て止めていない。完了した反復だけを使用した。','',
      '| 対象 | 完了反復数 | 固定入力家族 | 実測Macro-F1 | 置換時中央値 | 実測以上の反復数 | 参考上側p |','|---|---:|---|---:|---:|---:|---:|']
    for target,obj,families in [('P：被験者',person,['text','fusion']),('Q：回答',answer,['question_text','question_fusion'])]:
        for family in families:
            if target.startswith('P'):
                z=obj[family];obs=z['observed_f1'];median=z['null_median'];exceed=z['exceedances'];p=z['tail_p']
            else:
                z=obj[family]['macro_f1'];obs=z['observed'];median=z['null_median'];exceed=z['exceedances'];p=z['fixed_family_tail_p']
            label={'text':'テキスト2値','fusion':'テキスト2値＋音声3特徴','question_text':'設問ID＋テキスト2値','question_fusion':'同じ入力＋音声3特徴'}[family]
            lines.append(f'| {target} | {obj["completed"]} | {label} | {obs:.3f} | {median:.3f} | {exceed} | {p:.4f} |')
    lines+=['','pは `(実測以上の回数＋1)/(完了反復数＋1)`。入力家族と今回の設定選択範囲を固定した関連の診断である。テキストと正解の関係も置換で壊れるため、**テキストを条件にした音声の独立情報の厳密検定ではない**。','',
      '過去のVAD・特徴選定・AI採点・今回の全方式メニューの発見は、各置換でやり直していない。小さいpが得られても「過去の全探索を補正して偶然を否定した」「未知参加者への有効性が証明された」とは言わない。音声の上乗せについては、同じ入力の対応比較と追加群での失敗を重視する。']
    if person['fusion']['tail_p']<=.05:
        lines+=['','Pの統合は、今回の固定家族・群内置換の対照より高い成績だった。ただし「単なる無作為割当のモデルと同程度ではなかった」という範囲であり、過去の広い設定探索による偶然や、測定している心理状態の取り違えを排除した結果ではない。']
    if answer['question_text']['macro_f1']['fixed_family_tail_p']<=.05 and answer['question_fusion']['macro_f1']['fixed_family_tail_p']<=.05:
        lines+=['','Qはテキストと統合の両方が置換対照を上回った。しかし実測ではテキスト108件、統合105件の正解であり、統合側の小さいpを音声追加の有効性の証明と解釈しない。']
    return '\n'.join(lines)

def validate_numbers():
    p=pd.read_csv(OUT/'participant/metrics.csv');q=pd.read_csv(OUT/'main/metrics.csv')
    for scope,family,count in [('all28_LOPO','fusion',23),('all28_LOPO','text',14),('old20_to_new8','fusion',4),('old20_to_new8','text',6)]:
        assert int(p[(p.scope==scope)&(p.stage=='fixed')&(p.family==family)].correct.iloc[0])==count
    for scope,family,count in [('all28_LOPO','question_text',108),('all28_LOPO','question_fusion',105),('all28_LOPO','question_fusion_activity',116),('old20_to_new8','question_text',34),('old20_to_new8','question_fusion',26),('old20_to_new8','question_fusion_activity',30)]:
        assert int(q[(q.scope==scope)&(q.stage=='nested')&(q.family==family)].correct.iloc[0])==count
    for script in CODE.glob('*.py'):ast.parse(script.read_text(encoding='utf-8'),filename=str(script))

def main():
    answer=json.loads((OUT/'nested_null/summary.json').read_text());person=json.loads((OUT/'participant_null/summary.json').read_text());validate_numbers()
    original=pd.read_csv(SOURCE/'protected_input_hashes.csv');checks=[]
    for r in original.to_dict('records'):
        path=Path(r['path']);path=path if path.is_absolute() else ROOT/path;actual=sha(path);checks.append(dict(path=str(path),unchanged=actual==r['sha256'],sha256=actual))
    assert all(r['unchanged'] for r in checks),'Protected original input changed: do not claim preservation'
    csv_new('verification/final_protected_input_check.csv',checks)
    frozen=set()
    for manifest in [CODE/'required_source_manifest.csv',CODE/'verification/source_documents.csv']:
        for r in pd.read_csv(manifest).to_dict('records'):
            assert sha(r['path'])==r['sha256'],f"Frozen source changed: {r['path']}"
            frozen.add(r['path'])
    json_new('verification/final_frozen_sources_check.json',dict(n_unique_sources=len(frozen),all_fingerprints_match=True,
      scope='End-of-turn reproducibility freeze; distinct from before/after379-input protection.'))
    now=datetime.now(timezone.utc);elapsed=(now-START).total_seconds();jst=timezone(timedelta(hours=9))
    time_note=f'実作業開始：{START.astimezone(jst):%Y-%m-%d %H:%M:%S} JST。報告書作成：{now.astimezone(jst):%Y-%m-%d %H:%M:%S} JST。経過約{elapsed/60:.1f}分。今回の作業フォルダにのみ新規成果物を保存した。'
    env={name:metadata.version(name) for name in ['numpy','pandas','scikit-learn','scipy','matplotlib','openpyxl','librosa','soundfile']}
    integrity=f'保護対象の元音声・文字起こし・既存ラベル・採点関連等、計{len(checks)}ファイルについて、作業前マニフェストとのSHA-256一致を終了時にも確認した。再現用に追加保存した{len(frozen)}資源の指紋も照合したが、追加指紋は終了時点の再現性用で、作業前後比較とは区別する。既存ファイルの編集・追記・上書き・削除・移動・改名は行っていない。新規出力も同名の既存ファイルがあれば停止する仕様とした。分割検証・評価側ラベル変更に対する学習設定不変の点検・数式検算は `verification/` に保存した。これは全ての歴史的選択バイアスを否定する試験ではない。'
    environment='使用環境：Python '+sys.version.split()[0]+'、'+', '.join(f'{k} {v}' for k,v in env.items())+'。OMP／OpenBLAS／MKL各1スレッド。'
    template='\n\n'.join((CODE/'report_parts'/name).read_text(encoding='utf-8') for name in ['01_目的と方法.md','02_検証結果.md','03_頑健性と方針.md'])
    for token,value in [('{{TIME}}',time_note),('{{NULL_RESULTS}}',null_text(answer,person)),('{{INTEGRITY}}',integrity),('{{ENVIRONMENT}}',environment)]:template=template.replace(token,value)
    template=template.replace('../figures/','figures/');assert not re.search(r'\{\{[A-Z_]+\}\}',template)
    for link in re.findall(r'!\[[^]]*\]\(([^)]+)\)',template):assert (OUT/link).is_file(),link
    md_new('研究検証_全体報告.md',template)
    brief=f'''# 要点と次の行動

{time_note}

## 何を調べ、何が分かったか

- **元の82.1%が再現するか**：同じLR・補正・6回答加重平均を再学習し、23/28名を再現した。ただし旧20名→追加8名はテキスト6/8名、統合4/8名のままで、音声の上乗せは再現しなかった。
- **短い無回答を高く判定する原因**：内部発話割合100%でも、活動時間は0.53秒という「わかんないです」の例があった。LRの計算でも音声項が高判定を押していた。活動量追加で一部は直るが、被験者推定はテキストと同じ6/8名止まりだった。
- **音声固有の情報で良くなったのか**：活動量と文字数の相関は0.919。文字数・不明表現やTF-IDFを含むテキスト対照を置くと、音声の安定した上乗せは確認できなかった。
- **追加8名は悪いデータか**：ID・ファイル・文字起こしの対応には取り違えを示す不整合はなかった。得点範囲が28〜52点と狭く、筆記の総合点と口頭の説明内容も一致していない。追加音声が不良だとは判断しない。
- **方式選択自体も学習側で行ったらどうか**：回答内容の推定はテキスト系113/168件、音声系も候補にした場合114/168件。旧20名→追加8名は両方35/48件で同じだった。これは被験者得点ラベルの82.1%とは別課題。

## 今回行ったこと

被験者／回答の二つの目的を分離し、設問対照、文字数・不明表現・TF-IDF対照、活動量・ポーズ頻度、補正変更、VAD対照、順序分類、方式選択、採点感度、設問除外、不明表現なしの部分集団、分割変更、群間診断、固定効果回帰、正式得点のRidge回帰、誤推定のlogit分解を行った。正解置換もPで{person['completed']}回、Qで{answer['completed']}回、設定選択から再計算した。検出力の例示計算と、人間確認用28件セットも新規作成した。

## 次にすること

1. 主評価を「読解後の個人の得点」か「各回答の説明内容」か明記する。事前知識そのものとは分ける。
2. 内容採点の疑義とASRを、用意した28件セットで確認する。これは未実施で、AIの確定正解ではない。
3. 強いテキスト対照と、発話量・割合を分けた少数候補を固定する。追加8名を見て選び続けない。
4. 未使用の新規参加者で改善・悪化と不確実性を評価する。少人数ならパイロットとして限界も報告する。

原本{len(checks)}ファイルのハッシュ一致を最終確認。旧ラベル・モデル・音声は変更していない。詳細は[全体報告](研究検証_全体報告.md)、[人間確認用セット](review_packet/採点確認用_28件.md)、[図表一覧](図表一覧.md)を参照。
'''
    md_new('要点と次の行動.md',brief)
    progress=f'''# 進捗報告用：今回の追加検証

## 現在の問題

全28名のLOPOでは音声統合で82.1%を得たが、旧20名で学習して追加8名を推定すると、テキスト6/8名に対し統合は4/8名だった。そこで、音声追加が何を補っていたのか、追加群で悪化する理由が測定・回答量・正解基準・学習者の違いのどこにあるかを確認した。

## 行ったこと

多クラスロジスティック回帰と6回答の確信度加重平均で元結果を再現したうえで、学習側だけの設定選択、文字数・不明表現・文字TF-IDFを使うテキスト対照、活動量・ポーズ頻度、VAD・補正・順序分類の対照を比較した。別の補助課題として、既存AI暫定ラベルで回答内容を推定し、採点基準・設問除外・分割・訓練標本の感度も調べた。原音196本の左右・飽和・打消し、IDと文字起こしの対応、正式筆記得点と口頭内容の関係を点検した。正解置換もPで{person['completed']}回、Qで{answer['completed']}回、学習側設定選択からやり直した。

## 行ったことの結果

被験者単位の23/28名は再現したが、追加8名での音声の上乗せは再現しなかった。活動量を加えると6/8名まで戻る条件はあったが、テキスト単独と同数だった。回答単位では、「わかんないです」という短い発話でも内部発話割合100%となり、高判定へ押される例を確認した。一方、活動量と文字数の相関は0.919で、改善の一部は回答量の追加で説明できる可能性がある。入力方式自体を学習側で選ぶ回答推定は、テキスト系113/168件、音声系も候補にした場合114件で、追加群は両者35/48件と同じだった。音声ファイルの取り違えを示す不整合や、今回の技術基準での左右異常・飽和等はなかったため、追加群を不良データとする根拠は得られていない。ただし筆記得点と口頭の説明内容の関係は群・得点範囲・出題形式で異なり、正解基準も切り分ける必要がある。

## 次に行うこと

被験者の読解後総合得点Pを主評価、回答内容Qを補助評価とする位置付けを明記し、事前知識とは分ける。作成した28件の未記入セットで採点・ASRの疑義を確認し、発話量と割合を区別する。強いテキスト対照と少数の音声候補を固定したうえで、未使用の新規参加者に適用し、改善人数だけでなく悪化人数と不確実性を確認する。

※AI内容ラベルは人間の確定正解ではない。置換は過去の全VAD・特徴探索まで補正した検証ではない。追加8名も既に探索で参照済みであり、未使用の最終評価とは呼ばない。
'''
    md_new('進捗報告用_4段落.md',progress)
    figures=[('発表の導入：被験者単位の再現と追加群','図8_被験者単位_混同行列比較'),('原因の説明：短い無回答と正しい説明の誤り','表1_具体的な誤推定例'),
      ('音声追加の比較：文字側の対照','図2_回答単位_対照モデル比較'),('悪化も含む内訳','図3_追加8名_改善と悪化'),
      ('得点と口頭説明の対応・得点範囲調整','図7_筆記得点と口頭回答の対応_得点範囲調整あり_表示調整版'),('正解基準と設問分布','図1_正解基準と設問分布'),
      ('関連の統制分析','図4_音声関連_文字数調整前後'),('採点基準への依存','図5_採点基準による追加効果の変動'),('分割への依存','図6_被験者分割の感度'),
      ('境界を使わない得点回帰','図9_連続得点_Ridge回帰の対照'),('測定精度と分類目的は別','図10_測定精度と分類目的の違い'),('訓練標本の再抽出での安定性','図11_訓練再抽出_追加群での安定性')]
    lines=['# 図表一覧','', 'PNGは300dpi、PDFとSVGは拡大用。発表の主線には先頭5件から必要なものを選ぶ。旧版の図7も履歴として残すが、使用するなら得点範囲調整あり・表示調整版を推奨する。','']
    for purpose,name in figures:
        for ext in ['png','pdf','svg']:assert (OUT/'figures'/f'{name}.{ext}').is_file()
        lines.append(f'- {purpose}：[PNG](figures/{name}.png)／[PDF](figures/{name}.pdf)／[SVG](figures/{name}.svg)')
    md_new('図表一覧.md','\n'.join(lines))
    json_new('実行時間と環境.json',dict(start_utc=START.isoformat(),report_created_utc=now.isoformat(),elapsed_minutes=elapsed/60,environment=env,
      participant_label_permutations=person['completed'],answer_profile_permutations=answer['completed'],original_inputs_unchanged=len(checks),
      no_external_llm_inference=True,no_database_connections=True,no_original_models_replaced=True))
    manifest=[]
    for path in sorted(OUT.rglob('*')):
        if path.is_file():manifest.append(dict(path=str(path.relative_to(OUT)),bytes=path.stat().st_size,sha256=sha(path)))
    csv_new('成果物manifest.csv',manifest)
    structural=json.loads((OUT/'verification/final_structure.json').read_text())
    numerical=json.loads((OUT/'verification/report_claims_validation.json').read_text())
    json_new('final_validation.json',dict(report_metrics_checked=True,report_image_links_checked=True,scripts_ast_checked=True,protected_inputs_unchanged=len(checks),frozen_reproduction_sources_verified=len(frozen),
      structural_checks=structural['n_checks'],report_numerical_claims_verified=numerical['n_claims'],
      artifact_manifest_entries=len(manifest),artifact_manifest_sha256=sha(OUT/'成果物manifest.csv'),null_experiments_completed=True,
      warning='Exploratory reused data and AI content labels; no causal knowledge attribution or independent final validation.'))
    print('Final reports written;',round(elapsed/60,2),'minutes; originals preserved',len(checks),flush=True)
if __name__=='__main__':main()
