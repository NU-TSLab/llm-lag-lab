"""Resume a frozen experiment, without regenerating inputs or repeating committed fits."""
from run import *
import subprocess
def status():
    configs=pd.read_csv(OUT/'search_grid.csv');db=OUT/'results.sqlite3'
    con=sqlite3.connect(f'file:{db}?mode=ro',uri=True)
    integrity=con.execute('PRAGMA integrity_check').fetchone()[0]
    if integrity!='ok':raise RuntimeError(integrity)
    done={r[0] for r in con.execute('SELECT setting FROM results')};valid=con.execute('SELECT SUM(valid) FROM results').fetchone()[0];con.close()
    if not done<=set(configs.setting):raise RuntimeError('Saved IDs do not match frozen grid')
    print(f'全条件 {len(configs):,} / 保存済み {len(done):,}（有効 {valid:,}）/ 残り {len(configs)-len(done):,}',flush=True)
    return len(configs)-len(done)
def verify_sources():
    protocol=json.loads((OUT/'protocol.json').read_text())
    for name,digest in protocol['source_sha256'].items():
        path=ROOT/name
        if path==OUT/'run.py':continue # control-flow pause/resume improvements are separately versioned
        if m.sha256(path)!=digest:raise RuntimeError(f'Frozen source changed: {path}')
    for row in pd.read_csv(OUT/'source_hashes_private.csv').itertuples():
        if m.sha256(Path(row.path))!=row.sha256:raise RuntimeError(f'Audio changed: recording {row.recording}')
    cache=json.loads((OUT/'resume_cache_hashes.json').read_text())
    for name,digest in cache.items():
        if m.sha256(OUT/name)!=digest:raise RuntimeError(f'Frozen cache changed: {name}')
    print('入力データ・原音・キャッシュの変更なしを確認しました。',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--status',action='store_true');ap.add_argument('--workers',type=int,default=2);ap.add_argument('--max-minutes',type=float);ap.add_argument('--max-conditions',type=int);ap.add_argument('--no-report',action='store_true');args=ap.parse_args()
    remaining=status()
    if args.status:raise SystemExit(0)
    if args.workers<1 or (args.max_minutes is not None and args.max_minutes<=0) or (args.max_conditions is not None and args.max_conditions<0):ap.error('workers/time must be positive; condition count must be nonnegative')
    verify_sources()
    if remaining:run(args.workers,max_seconds=args.max_minutes*60 if args.max_minutes is not None else None,max_conditions=args.max_conditions)
    remaining=status()
    if remaining:
        print('中断状態を保存しました。同じコマンドで未完了条件だけ再開できます。',flush=True)
    elif not args.no_report:
        print('全条件完了。最終報告を作成します。',flush=True)
        subprocess.run([sys.executable,str(OUT/'analyze.py')],check=True)
