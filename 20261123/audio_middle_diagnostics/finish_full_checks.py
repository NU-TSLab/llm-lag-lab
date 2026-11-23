"""Finish and record the exhaustive robustness checks after the main run succeeds."""
from pathlib import Path
import csv,datetime as dt
import json,math,subprocess,sys,time
HERE=Path(__file__).resolve().parent
JST=dt.timezone(dt.timedelta(hours=9))

def call(*arguments):
    subprocess.run([sys.executable,'-B',*arguments],cwd=HERE,check=True)

def report(done):
    def data(p):
        with (HERE/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    ref=[r for r in data('exhaustive_final_tables/exhaustive_metrics.csv') if r['scope']=='train22_test6' and r['scheme']=='weighted_all28']
    tables=[('現行の検出条件',ref),('0.35秒区切り',data('exact_vad_gap035.csv')),('旧検出設定',data('exact_vad_legacy.csv')),('検出閾値を1 dB下げる',data('exact_vad_shift0.csv'))]
    labels={'rel/rel':'安定化相対差','raw/raw':'補正なし','diff/diff':'単純差'}
    lines=['# 22名学習6名評価の全分割による追加確認','',
           '22名を学習、残り6名を評価とする選び方376,740通りをすべて使い、補正式による差が分割の抽出方法や発話区間の測定方法に依存するかを確認した。同じ28名での延べ評価であり、新規参加者での検証ではない。', '',
           '| 発話検出 | 基準音声補正（両特徴共通） | 中Recall | 中Precision | Accuracy | 低→中 | 高→中 |',
           '|---|---|---:|---:|---:|---:|---:|']
    for name,rows in tables:
        for r in rows:
            if r['aggregation'] not in ('conf','確信度加重') or r['config'] not in labels:continue
            pct=lambda key:f'{float(r[key]):.1%}'
            lines.append(f"| {name} | {labels[r['config']]} | {pct('mid_recall')} | {pct('mid_precision')} | {pct('acc')} | {int(r['false_mid_low']):,} | {int(r['false_mid_high']):,} |")
    lines+=['','中Recallは「正解が中の評価のうち中と判定した割合」。中Precisionは「中と判定したうち正解も中だった割合」。人数欄の値は延べ評価件数。',
            '',f"完了時刻（日本時間）：{done['finished_jst']}。基準の検証と再実行方法は [主報告](中理解度の誤分類と音声補正の検証.md) に記載。",'']
    with (HERE/'全分割と測定感度の追加結果.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))

def main():
    day_start_ns=time.time_ns();start=time.monotonic();last=0
    while not list(HERE.glob('run_exhaustive_*.json')):
        n=len(list((HERE/'exhaustive_test6').glob('*.npz')))
        if n!=last: print('Complete primary blocks:',n,'/',math.ceil(math.comb(28,6)/128),flush=True);last=n
        time.sleep(25)
    for n in (1,3,6):assert len(list((HERE/f'exhaustive_test{n}').glob('*.npz')))==math.ceil(math.comb(28,n)/128)
    if not (HERE/'exhaustive_final_tables/exhaustive_checks.json').exists():call('summarize.py','exhaustive','--require-complete')
    call('exhaustive_vad.py','--workers','4')
    record=dict(stage='complete',driver_start_jst=dt.datetime.fromtimestamp(day_start_ns/1e9,JST).isoformat(),
                finished_jst=dt.datetime.now(JST).isoformat(),driver_elapsed_seconds=time.monotonic()-start,
                scopes=[28,3276,376740],alternate_vad_22_6_settings=['gap035','legacy','shift0'],
                result_files=['exhaustive_final_tables/exhaustive_metrics.csv','exact_vad_gap035.csv','exact_vad_legacy.csv','exact_vad_shift0.csv'])
    report(record)
    with (HERE/'全分割検証_完了時刻.json').open('x',encoding='utf-8') as f:json.dump(record,f,indent=2,ensure_ascii=False)
    print(json.dumps(record,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
