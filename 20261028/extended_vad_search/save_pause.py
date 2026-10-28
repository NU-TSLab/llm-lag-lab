"""Document the user-requested pause, without starting any model training."""
from run import *
if __name__=='__main__':
    con=sqlite3.connect(f'file:{OUT / "results.sqlite3"}?mode=ro',uri=True)
    assert con.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    grid=pd.read_csv(OUT/'search_grid.csv');done={r[0] for r in con.execute('SELECT setting FROM results')};remaining=grid[~grid.setting.isin(done)]
    remaining.to_csv(OUT/'remaining_conditions_at_pause.csv',index=False,encoding='utf-8-sig')
    metrics=[]
    for setting,valid,blob in con.execute('SELECT * FROM results'):
        if not valid:continue
        z=json.loads(blob)
        for row in z['summary']:metrics.append(dict(**z['config'],**row))
    met=pd.DataFrame(metrics);met.to_csv(OUT/'partial_metrics_at_pause.csv',index=False,encoding='utf-8-sig')
    best=met[(met.evaluation=='all28_LOPO')&(met['mode']=='fusion')].sort_values(['correct','macro_f1','middle_recall'],ascending=False).iloc[0]
    valid=con.execute('SELECT SUM(valid) FROM results').fetchone()[0]
    previous=json.loads((OUT/'progress.json').read_text());start=json.loads((OUT/'execution.json').read_text())['start_utc'];last_commit=datetime.fromtimestamp((OUT/'results.sqlite3').stat().st_mtime,timezone.utc).isoformat()
    state=dict(stage='paused_by_user',checked_utc=datetime.now(timezone.utc).isoformat(),completed=len(done),valid=valid,invalid=len(done)-valid,total=len(grid),remaining=len(remaining),best_all28_fusion=int(best.correct),last_commit_utc=last_commit,initial_start_utc=start,initial_reported_active_seconds_lower_bound=previous.get('elapsed_session_seconds'),note='Only committed results retained. Any in-flight/uncommitted conditions will be recomputed on resume. Search is incomplete.')
    (OUT/'pause_checkpoint.json').write_text(json.dumps(state,ensure_ascii=False,indent=2));(OUT/'progress.json').write_text(json.dumps(state,ensure_ascii=False,indent=2))
    (OUT/'resume_cache_hashes.json').write_text(json.dumps({f:m.sha256(OUT/f) for f in ['energy_cache.npz','recording_map.csv','input_snapshot.csv','search_grid.csv']},indent=2))
    report=f'''# 中断時点の結果と再開方法

ユーザーの停止指示により中断。保存済み{len(done):,}条件（有効{valid:,}・発話未検出で不採用{len(done)-valid:,}）、残り{len(remaining):,}条件。全{len(grid):,}条件の探索は未完了。

全28名・統合モデルの暫定最高：{int(best.correct)}/28名（{best.accuracy:.1%}）、Macro-F1 {best.macro_f1:.3f}、中Recall {best.middle_recall:.1%}。
該当候補：alpha={best.alpha:g}、cap={best.cap_db:g} dB、shift={best.shift_db:g} dB、無音区切り={best.gap_seconds:g}秒、最短発話={best.min_speech_seconds:g}秒。
これは途中経過の探索値であり、全設定中の最良値や未知被験者の精度を示すものではない。

## 再開

```bash
bash /home/ts-lab/LLM/LLM_Main/20261028/extended_vad_search/resume_remaining.sh
```

このスクリプトが既存のrakuten-envを使用するので、仮想環境のactivateは不要。実行場所は任意。
原音・保存入力・キャッシュが変更されていないか確認した後、SQLiteに保存済みの条件を除き、残りだけを探索する。不採用条件も検証済みとしてスキップする。

## 状態だけ確認（学習しない）

```bash
bash /home/ts-lab/LLM/LLM_Main/20261028/extended_vad_search/resume_remaining.sh --status
```

## 時間・件数を区切る

```bash
bash /home/ts-lab/LLM/LLM_Main/20261028/extended_vad_search/resume_remaining.sh --max-minutes 60
bash /home/ts-lab/LLM/LLM_Main/20261028/extended_vad_search/resume_remaining.sh --max-conditions 1000
```

既定は2プロセス。`--workers 4`で変更できるが実行負荷に注意。今回の速度から残りは2プロセスでおよそ60～75分が目安で、環境負荷によって変わる。
Ctrl+Cを1回押すと新規条件の投入をやめ、実行中の少数条件を保存して終了する。次に同じコマンドを実行すると未完了分から再開する。
時間制限時も同様で、保存処理・投入済み数条件の完了まで数秒程度超過する場合がある。

## 完了後

全条件終了後に自動で`analyze.py`を実行し、`長時間探索_最終報告.md`、全条件一覧、候補設定、改善・悪化一覧、再学習した探索用候補モデルをこのフォルダに保存する。
別途144候補の粗いNested検証は既に終了しており、その結果も集計する。全20,989候補をNested検証したという意味ではない。

`prepare`を再実行したり、データや探索設定を書き換えたりする必要はない。変更する場合は、既存結果との混在を避けるため別フォルダで新規実験を行うこと。
今回の既存本番モデル・原音・正解ラベルは変更していない。
'''
    (OUT/'中断結果と再開方法.md').write_text(report,encoding='utf-8');print(json.dumps(state,ensure_ascii=False,indent=2))
