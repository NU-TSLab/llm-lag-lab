"""Generate the standings and confusion matrices for the final report."""
import csv
import json
import os
from pathlib import Path

CODE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('MAIN_LEVEL2_OUT',str(CODE))).resolve()
assert OUT==CODE or CODE in OUT.parents
T=OUT/'tables'
NAMES={'saved_LR':'従来難易度＋LR（現行）','same_features_LR_vote':'従来難易度＋LR（最多票）',
       'same_features_threshold':'従来難易度＋固定閾値','same_features_60_40':'従来難易度＋6:4',
       'original_features_LR':'元アプリの難易度＋LR（確率集約）','original_features_LR_vote':'元アプリの難易度＋LR（最多票）',
       'original_features_threshold':'元アプリの難易度＋固定閾値','original_features_60_40':'元アプリの難易度＋6:4',
       'original_features_LLM':'元アプリの難易度＋元LLM','same_features_LLM':'従来難易度＋元LLM'}

def read(name):
    with (T/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def main():
    mx=read('metrics.csv'); conf=read('confusion.csv')
    ext=json.loads((T/'extraction.json').read_text())
    status=json.loads((T/'llm_status.json').read_text())
    lines=['# 比較結果：main_level_2 の判定を口頭回答に適用',
           '', '2026-12-14 JST。既存データの探索的再分析。旧28名を主、32名は参考。詳細は[事前プロトコル](protocol.md)。',
           '', '## 現行との違い', '',
           '現行のテキスト2特徴は、回答の難易度2値を使ってロジスティック回帰を学習し、6回答の予測確率を加重平均する。対して元アプリは入力が1文（主に質問文）で、同じ名前の2指標でも文章難易度は元のragdbでL2距離が近い5文の単純平均、語彙は元の辞書・抽出規則に従う。最終判定は数値2つをgpt-oss-120bへ渡した結果。別途出力する「GPTのみ」は上書きされ、応答の制御には使われない。',
           '', '分類プロンプトには、①低＝文章≤1.5かつ語彙≤1、高＝文章>2.4または語彙≥2、それ以外は中、②文章×.6＋語彙×.4を1と2で区切る、という2条件が同居する。例えば文章1.50・語彙1.00は①「低」、②「中」（加重値1.30）。この2条件を別々にコード化した。元アプリは6回答の集約を定めていないため、新たに最多票（同票は中）を使った。LRの集約を最多票にした対照も載せた。',
           '', f'元アプリの特徴は{ext["rows"]}回答で算出（空{ext["missing"]}）。元のDBから参照文{ext["db_rows"]["sentence_difficulty"]}文、専門語辞書{ext["db_rows"]["technical_terms"]:,}行を読み取り専用で使用。旧20名は保存済み人手参照、追加8名と追加4名は保存済みASR。保存済み現行LRの被験者確率・回答確率・重みを再現した。',
           '', '## 精度', '']
    for n in ['28','32']:
        lines += [f'### {n}名'+('（主）' if n=='28' else '（参考）'),'',
                  '| 方式 | 正解数（正解率） | 中の正解数 | 中と判定した人数 | Macro-F1 |',
                  '|---|---:|---:|---:|---:|']
        for r in mx:
            if r['cohort_size']!=n:continue
            lines.append(f'| {NAMES[r["model"]]} | {r["correct"]}/{n}（{float(r["accuracy"]):.1%}） | {r["mid_correct"]}/{r["mid_true"]} | {r["pred_mid"]} | {float(r["macro_f1"]):.3f} |')
        lines.append('')
    lines+=['## 旧28名の混同行列','', '各セルは「低と予測／中と予測／高と予測」の人数。行は正解ラベル。','',
            '| 方式 | 正解「低」 | 正解「中」 | 正解「高」 |','|---|---:|---:|---:|']
    for k,name in NAMES.items():
        if k not in ('saved_LR','original_features_LR','original_features_threshold','original_features_60_40','original_features_LLM'):continue
        rows=[r for r in conf if r['cohort_size']=='28' and r['model']==k]
        if not rows:continue
        assert [r['actual'] for r in rows]==['低','中','高']
        cells=['／'.join(r[x] for x in ('pred_low','pred_mid','pred_high')) for r in rows]
        lines.append('| '+' | '.join([name,*cells])+' |')
    lines+=['','## 何が変わったか（旧28名）','']
    r28={r['model']:r for r in mx if r['cohort_size']=='28'}
    comparisons=[('saved_LR','same_features_LR_vote','集約だけを変更（確率加重→最多票）'),
                 ('same_features_LR_vote','same_features_threshold','同じ難易度・最多票で、判定をLR→固定閾値へ'),
                 ('same_features_LR_vote','same_features_60_40','同じ難易度・最多票で、判定をLR→6:4へ'),
                 ('saved_LR','original_features_LR','LR・確率加重を固定し、難易度抽出だけを変更'),
                 ('same_features_threshold','original_features_threshold','固定閾値・最多票を固定し、難易度抽出だけを変更'),
                 ('same_features_60_40','original_features_60_40','6:4・最多票を固定し、難易度抽出だけを変更')]
    for x,y,note in comparisons:
        a,b=r28[x],r28[y]
        lines.append(f'- {note}：全体 **{a["correct"]}→{b["correct"]}名**、「中」の正解 {a["mid_correct"]}→{b["mid_correct"]}名。「中」と判定した人数 {a["pred_mid"]}→{b["pred_mid"]}名。')
    lines+=['','テキストの分類対象は全体の筆記得点帯であり、模範解答に照らした回答内容の正誤ではない。「中」の正解数が増えても、他クラスを「中」と判定していないか混同行列とMacro-F1で確認する。',
            '', '## 元LLMの実行状況','']
    if status['status']=='complete':
        lines+=['元の分類プロンプト、元のモデル名とクライアントを使用。モデル呼び出しは設定先だけに行い、音声・本文・ラベル・IDは送っていない。']
    elif status['reason']=='configured intranet host did not resolve':
        lines+=['設定済みの研究室サーバーのホスト名をこの環境から解決できず、元のLLMによる分類は実行できなかった。**固定閾値と6:4はプロンプトの規則を数式化した結果であり、main_level_2.pyそのものの実測精度ではない。** 別モデルで代用せず、通信エラーを「中」に数えていない。']
    else:
        lines+=['元のLLMによる全対象の分類は完了せず、成績に含めていない。別モデルで代用せず、通信エラーを「中」に数えていない。']
    lines+=['','[精度CSV](tables/metrics.csv)｜[混同行列CSV](tables/confusion.csv)｜[被験者別結果](tables/predictions.csv)｜[抽出の検査](tables/extraction.json)｜[転記・参照文の照合](tables/input_audit_checked.json)｜[LLM接続結果](tables/llm_status.json)','']
    with (OUT/'report.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))

if __name__=='__main__':main()
