"""Create a randomized listening checklist without model predictions or paper labels."""
import csv
import os
from pathlib import Path
import random

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/'candidate_data_quality_recheck'
LISTEN=OUT/'聴取チェック'
KEY=OUT/'private_listening_key'
SEED=2026112608


def save(path, rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    with (ROOT/'20261112/repeated_holdout22_6/people.csv').open(encoding='utf-8-sig') as f:
        middle={r['participant_id'] for r in csv.DictReader(f) if r['truth']=='中'}
    with (HERE/'tables/audio_inventory.csv').open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['participant_id'] in middle and r['kind']=='answer']
    assert len(middle)==9 and len(rows)==54
    os.umask(0o077)
    assert not LISTEN.exists() and not KEY.exists()
    (LISTEN/'audio').mkdir(parents=True,mode=0o700)
    KEY.mkdir(mode=0o700)
    random.Random(SEED).shuffle(rows)
    form=[];key=[]
    for i,r in enumerate(rows,1):
        tag=f'L{i:03d}'; audio=Path('audio')/f'{tag}.wav'
        source=(ROOT/r['file']).resolve(strict=True)
        assert source.is_relative_to(ROOT)
        # Symlinks keep the unmodified original waveform; no duplicate data is created.
        (LISTEN/audio).symlink_to(source)
        form.append({'聴取ID':tag,'設問':r['question_id'],'音声':audio.as_posix(),
                     '回答の冒頭または末尾が欠けている_はい_いいえ_不明':'',
                     '欠けや物音の時刻_秒':'','聞こえた発話_誤読も残す':'',
                     '最初に声が聞こえた秒':'','最初の声_フィラー_うなり_説明_その他':'',
                     '回答内容を話し始めた秒_説明なしなら空欄':'','備考':''})
        key.append({'聴取ID':tag,'被験者ID':r['participant_id'],'設問':r['question_id']})
    save(LISTEN/'聴取確認表.csv',form);save(KEY/'対応表.csv',key)
    (LISTEN/'使い方.txt').write_text(
        '評価結果・文字起こし・対応表を見ずに、音声だけを聞いて記録してください。\n'
        '冒頭・末尾の欠けは根拠がはっきりするものだけ「はい」、無音や一時停止だけでは判定しません。\n'
        '最初の声と、質問に対して答え始めた声は区別します。音が判別できなければ「不明」とします。\n'
        '録音内に質問者の音声はありません。時刻はファイル先頭を0秒とします。\n'
        '音声はローカルの元ファイルへのリンクです。研究室内で管理してください。\n',
        encoding='utf-8')
    assert all((LISTEN/r['音声']).is_file() for r in form)


if __name__=='__main__':
    main()
