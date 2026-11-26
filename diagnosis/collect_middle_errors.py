"""Copy the files for middle-class errors in either primary diagnostic evaluation."""
import csv
import hashlib
import os
import shutil
from collections import Counter
from pathlib import Path


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    diagnosis = Path(__file__).resolve().parent
    root = diagnosis.parent
    tables = diagnosis / 'tables'
    out = diagnosis / 'middle_error_cases'
    if out.exists():
        raise FileExistsError(out)
    scope_names = {'lopo': '28名LOPO', 'old20_new8': '旧20名で学習→追加8名を評価'}
    labels = {'0': '低', '1': '中', '2': '高'}
    all_preds = read(tables / 'participant_predictions.csv')
    preds = [r for r in all_preds if r['scope'] in scope_names and r['model'] == 'fusion' and r['true'] == '1']
    ids = sorted({r['participant_id'] for r in preds if r['pred'] != '1'})
    by_pred = {(r['participant_id'], r['scope']): labels[r['pred']] for r in preds}
    transcripts = {(r['participant_id'], r['question_id']): r['transcript_original']
                   for r in read(root / '20261109/answer_label_independent_trial/outputs/run_ucqyxsb4/新規_回答内容ラベル168.csv')}
    answer_preds = read(tables / 'answer_predictions.csv')
    inventory = read(tables / 'audio_inventory.csv')
    files = []
    summary = []
    for pid in ids:
        subset = [r for r in inventory if r['participant_id'] == pid]
        assert Counter(r['kind'] for r in subset) == {'answer': 6, 'baseline': 1}
        assert {r['question_id'] for r in subset if r['kind'] == 'answer'} == {f'q{i}' for i in range(1, 7)}
        p = next(r for r in preds if r['participant_id'] == pid)
        summary.append({'被験者ID': pid, '収集群': p['cohort'], '筆記得点': p['score'], '正解ラベル': '中',
                        **{name + 'の予測': by_pred.get((pid, scope), '対象外') for scope, name in scope_names.items()}})
        for r in subset:
            kind, q = r['kind'], r['question_id']
            source = (root / r['file']).resolve(strict=True)
            assert source.is_relative_to(root) and sha(source) == r['sha256']
            rel = Path(pid) / ('回答音声' if kind == 'answer' else '基準音声') / f'{pid}_{q or "baseline"}.wav'
            files.append((source, rel, r['sha256']))
            if kind == 'answer':
                assert transcripts[pid, q].strip()

    os.umask(0o077)  # Keep copies of participant recordings private to the local account.
    out.mkdir()
    manifest = []
    for source, rel, digest in files:
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out / rel)
        assert sha(out / rel) == digest
        manifest.append({'コピー先': rel.as_posix(), 'SHA-256': digest, '原本一致': True})
    shutil.copyfile(root / '問題文.txt', out / '口頭試問_q1-q6.txt')
    write(out / '対象者一覧.csv', summary)
    write(out / '音声コピー照合.csv', manifest)
    for pid in ids:
        folder = out / pid
        tx = folder / '文字起こし'
        tx.mkdir()
        for n in range(1, 7):
            q = f'q{n}'
            (tx / f'{pid}_{q}.txt').write_text(transcripts[pid, q] + '\n', encoding='utf-8')
        write(folder / '被験者単位の予測.csv', [r for r in all_preds if r['participant_id'] == pid and
                                               r['scope'] in scope_names and r['model'] in ('text', 'audio', 'fusion')])
        write(folder / '回答別の予測.csv', [r for r in answer_preds if r['participant_id'] == pid and
                                           r['scope'] in scope_names and r['model'] in ('text', 'audio', 'fusion')])
    (out / 'README.txt').write_text(
        '対象：2026年11月26日の診断で、筆記得点に基づく正解が「中」であり、\n'
        'テキスト＋音声統合が「低」または「高」と予測した被験者。28名LOPOと旧20→追加8のいずれかに該当すれば収録。\n'
        '「対象外」は、旧群に属し旧20→追加8の評価対象でないことを表す。\n\n'
        '各被験者のフォルダ：口頭試問の回答音声6件、通常会話の基準音声1件、既存の文字起こし6件、予測CSV。\n'
        '文字起こしには誤認識の可能性があり、今回修正していない。\n'
        '予測CSVのラベル番号は 0=低、1=中、2=高。\n'
        '回答別CSVの inherited_subject_label は筆記の被験者ラベルであり、その回答内容の正解ラベルではない。\n'
        '音声は切り出し直しや音量変更をせず、原本のままコピーした。照合結果は「音声コピー照合.csv」。\n'
        '研究データを含むため、研究室の取扱いに従うこと。\n', encoding='utf-8')
    assert len(list(out.rglob('*.wav'))) == 7 * len(ids)
    assert sum(len(list((out / pid / '文字起こし').glob('*.txt'))) for pid in ids) == 6 * len(ids)
    print(f'{out}: {len(ids)}人、回答音声{6*len(ids)}件、基準音声{len(ids)}件。全音声が原本と一致。')


if __name__ == '__main__':
    main()
