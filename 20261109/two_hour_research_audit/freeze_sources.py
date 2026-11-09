"""End-of-turn reproducibility fingerprints. Not a retroactive before/after protection claim."""
from common import *
from datetime import datetime,timezone

def main():
    previous=pd.read_csv(SOURCE/'protected_input_hashes.csv');paths={Path(r.path) if Path(r.path).is_absolute() else ROOT/r.path for r in previous.itertuples()}
    extra=[SOURCE/'新規_回答内容ラベル168.csv',SOURCE/'protected_input_hashes.csv',ROOT/'テスト採点.xlsx',
      ROOT/'20261023/oral_answer_paper_proxy/evaluate.py',ROOT/'20261022/evidence_based_improvement/compare.py',
      ROOT/'20261019/comprehension_models/model_utils.py',ROOT/'20261028/extended_vad_search/run.py',
      ROOT/'20261028/extended_vad_search/source_hashes_private.csv',ROOT/'20261028/cohort_audit/participant_features.csv',
      ROOT/'20261107/vad_listening_audit/recording_quality.csv',ROOT/'20261107/vad_listening_audit/聴取確認_回答 (1).json',
      ROOT/'20261109/fixed_vad_classification_comparison/recording_features.csv',ROOT/'20261109/fixed_vad_classification_comparison/human_audit_metrics.csv',
      ROOT/'20261109/fixed_vad_classification_comparison/classification_metrics.csv']
    paths.update(extra);paths.update((ROOT/'20261107/vad_listening_audit/private').glob('recording_*.npz'))
    rows=[dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(paths)]
    csv_new('required_source_manifest.csv',rows);json_new('required_source_manifest_note.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),n_files=len(rows),
      distinction='This end-of-turn manifest freezes all listed sources for future reproduction. Before/after unchanged claims use the separate pre-existing379-input manifest.'))
    print('Frozen exact source fingerprints',len(rows),flush=True)
if __name__=='__main__':main()
