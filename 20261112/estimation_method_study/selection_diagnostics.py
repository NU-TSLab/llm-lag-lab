"""Descriptive setting-choice diagnostics; no additional search or label changes."""
from research import *
from methods import CONFIG


def main():
    f=pd.read_csv(OUT/'main/choices.csv');rows=[]
    for (scope,family,method),z in f.groupby(['scope','family','method']):
        counts=z.config.value_counts().sort_index()
        for config,n in counts.items():
            rows.append(dict(scope=scope,family=family,method=method,config=int(config),
                parameters=json.dumps(CONFIG[method][int(config)],ensure_ascii=False,sort_keys=True),
                selected_folds=int(n),total_folds=len(z),fraction=float(n/len(z))))
    csv_new('diagnostics/configuration_selection_frequency.csv',rows)
    f=pd.read_csv(OUT/'foundation_nested/choices.csv')
    winner=f.groupby(['scope','selection','selected_family','selected_method']).size().reset_index(name='folds')
    csv_new('diagnostics/foundation_selection_frequency.csv',winner)
    # Ten named approaches, rather than count every correlated hyperparameter variant as a vote.
    from plot_results import PANEL
    p=pd.read_csv(OUT/'comparisons/all_predictions.csv');p=p[(p.scope=='old20_to_new8')&p.variant.isin([r[0] for r in PANEL])]
    individual=[]
    for pid,z in p.groupby('participant_id'):
        individual.append(dict(participant_id=pid,truth=z.truth.iloc[0],named_methods=len(z),
            correct_methods=int(z.truth.eq(z.predicted).sum()),
            low_predictions=int(z.predicted.eq('低').sum()),mid_predictions=int(z.predicted.eq('中').sum()),
            high_predictions=int(z.predicted.eq('高').sum())))
    csv_new('diagnostics/new8_error_agreement.csv',individual)
    lines=['# 設定選択と誤分類の安定性：補足点検','',
        '保存済みの学習側選択を集計した。追加のパラメータ探索や正解ラベルの変更は行っていない。',
        '', '## 被験者平均LRのCは固定した最良値だったのか','',
        '全28名の統合条件で選ばれたCの頻度は次の通り。評価に残す人が変わると、学習側だけで選ぶ値も変わった。',
        '', '|C|選択回数|','|---|---|']
    for r in pd.DataFrame(rows).query("scope=='all28_LOPO' and family=='fusion' and method=='lr_mean'").itertuples():
        lines.append(f"|{CONFIG['lr_mean'][r.config]['C']}|{r.selected_folds}/28|")
    lines+=['','これは他の人の正解を知って条件を切り替えたのではない。各評価者を除いた学習者だけで設定を選び直した結果である。一方、選択頻度が高いだけで独立した有効性が証明されるわけでもない。',
        '', '## 新モデルも候補に入れたとき、何が選ばれたか','',
        '全28名のモデル選択では、従来の回答単位LRが26回、被験者平均LRが1回、TabPFN-Fastが1回選ばれた。旧20名だけで条件を選び追加8名へ適用する場合も、統合候補からは従来LRが選ばれた。新モデルの見かけの得意例だけを見て置き換える根拠は得られなかった。',
        '', '## どの人に誤分類が集中したか','',
        '図1の名前付き10方式について、追加8名の正解数を集計した。これは方式間の一致の記述であり、10票の独立した証拠ではない。',
        '', '|匿名ID|正解P|正解した方式数|低予測数|中予測数|高予測数|','|---|---|---|---|---|---|']
    for r in individual:lines.append('|'+ '|'.join(map(str,[r['participant_id'],r['truth'],f"{r['correct_methods']}/10",r['low_predictions'],r['mid_predictions'],r['high_predictions']]))+'|')
    lines+=['','複数方式で間違う人がいても、その音声や正解ラベルが悪いと判明したわけではない。特徴に目標Pの識別情報が足りない、学習群と関係が異なる、得点境界に近いなどの可能性は残る。ここから人を除外したり、人別に最も良い方式を選ぶことは行わない。',
        '', '全体の結果・解釈は [総合報告](推定方法検討_総合報告.md)、入力の定義は [処理仕様](処理仕様_入力と学習.md) を参照。']
    md_new('設定選択と誤分類の安定性_補足.md','\n'.join(lines)+'\n')
    print(pd.DataFrame(individual).to_string(index=False),flush=True)


if __name__=='__main__':main()
