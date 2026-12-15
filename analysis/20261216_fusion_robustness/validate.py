"""Check artifacts, validate table relationships, and write an inventory."""
import re
from PIL import Image
from core import HERE, T, OUT, IDS, KEY, Y, require, pick
import json
import numpy as np
import pandas as pd

def read(n):return pd.read_csv(T/n)

def main():
    require()
    for name,key,nc in [('vad','condition',243),('formula','condition',7),('baseline',None,1),('llm','run',None)]:
        m=read(name+'_metrics.csv');d=read(name+'_predictions.csv');c=read(name+'_confusion.csv')
        g=[key,'mode'] if key else ['mode']
        if nc is not None and key:assert m[key].nunique()==nc
        assert len(d)==32*len(m) and len(c)==9*len(m)
        assert not d.duplicated([*g,'participant_id']).any()
        assert (d.groupby(g).size()==32).all() and (c.groupby(g)['count'].sum()==32).all()
        for k,l in d.groupby(g):
            l=l.set_index('participant_id',verify_integrity=True).loc[IDS]
            assert np.array_equal(l.truth_code,Y)
        mm=m.set_index(g).correct.sort_index()
        agree=d.assign(right=d.truth_code==d.pred).groupby(g).right.sum().sort_index()
        assert mm.equals(agree)
        cm=c.assign(right=c['count'].where(c.actual==c.prediction,0)).groupby(g).right.sum().sort_index()
        assert mm.equals(cm)
    assert len(read('coefficient_folds.csv'))==288 and len(read('coefficient_summary.csv'))==9
    assert len(read('paired_differences.csv'))==6
    r=read('llm_runs.csv');rr=read('llm_metrics.csv')
    assert r.loc[r.used,'run'].tolist()==sorted(rr.run.unique())
    j=json.loads((T/'llm_repeat_status.json').read_text())
    if j['status']=='complete':
        assert len(r)==6 and r.used.all() and (r.errors==0).all()
        assert len(read('llm_answer_labels.csv'))==6*192
    for f in (OUT/'figures').glob('*.png'):
        with Image.open(f) as im:im.verify()
    inventory=['# 作成ファイル一覧','','既存のファイル・結果・キャッシュ・DBへの変更なし。','']
    for sub in ['', 'tables', 'figures', 'logs']:
        group=OUT/sub
        files=sorted(p for p in group.iterdir() if p.is_file())
        if sub=='' and OUT!=HERE:
            files+=sorted(HERE.glob('*.py'))
        inventory.extend([f'## {sub or "分析ルート"}',''])
        for p in files:
            if p.parent==group:
                inventory.append(f'- [{p.name}]({p.relative_to(OUT)})')
            else:inventory.append(f'- {p.name}（親フォルダのスクリプトを再利用）')
        if not sub:inventory.append('- inventory.md（この一覧）')
        inventory.append('')
    inventory+=['## キャッシュ','',
                '- cache/vad_features.npz：新規生成。既存VADキャッシュと4名の再エネルギー計算から作った入力特徴。'
                'ほかに実行時ライブラリのキャッシュが含まれる。','']
    if (OUT/'logs/statistics_checked.log').exists():
        inventory+=['初回の対応置換集計は配列形状の不一致で中断。入力値・条件は変えず配列の展開を修正して再実行し、'
                    '最終の対応比較と係数検査は成功した。初回ログも残している。','']
    with (OUT/'inventory.md').open('x',encoding='utf-8') as f:f.write('\n'.join(inventory))
    report=(OUT/'report.md').read_text()
    for link in re.findall(r'\]\(([^)]+)\)',report):
        assert (OUT/link).exists(), link
    print('Validated: per-condition metrics, predictions, confusion matrices, complete-run counts, figures, and report links.',flush=True)

if __name__=='__main__':main()
