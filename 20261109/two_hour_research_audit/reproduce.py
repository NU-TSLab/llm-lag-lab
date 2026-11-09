"""Re-run into a NEW output folder. Existing result files are never overwritten."""
from pathlib import Path
import os,sys,argparse,subprocess,csv,hashlib,ast
from datetime import datetime,timedelta,timezone

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
STEPS=['label_audit.py','main_comparisons.py','label_sensitivity.py','sparse_text_control.py',
 'detector_target_control.py','ordinal_control.py','text_length_control.py','within_person_association.py',
 'within_person_text_controls.py','cohort_diagnostic.py','repeated_group_sensitivity.py',
 'paired_analysis.py','explain_cases.py','matched_training_cohorts.py','participant_target_control.py',
 'question_exclusion_control.py','volume_without_question_id.py','nonanswer_stratum_control.py',
 'continuous_score_control.py','target_alignment.py','alignment_deep_audit.py',
 'participant_case_diagnostics.py','make_review_packet.py','alignment_exact_sensitivity.py',
 'nested_family_selection.py','paper_reliability_control.py','simple_baselines.py','prospective_power.py',
 'regression_pairing.py','training_resample_sensitivity.py','feature_overlap_and_mask_audit.py','source_document_audit.py','raw_audio_quality_audit.py',
 'check_integrity_and_leakage.py','create_figures.py',
 'create_additional_figures.py','create_alignment_range_figure.py','create_training_resample_figure.py']

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--null-minutes-each',type=float,default=0);parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    if 0<args.null_minutes_each<3:raise ValueError('Use zero to skip null experiments, or allow at least three minutes per null experiment.')
    destination=args.output.resolve();destination.relative_to(ROOT)
    if destination.exists():raise FileExistsError('Specify a completely new output folder; never overwrite a past run.')
    verified=set()
    for manifest in [HERE/'required_source_manifest.csv',HERE/'verification/source_documents.csv']:
        if not manifest.is_file():raise FileNotFoundError('Exact-source manifest is required for safe reproduction.')
        with manifest.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                digest=hashlib.sha256()
                with Path(row['path']).open('rb') as source:
                    for block in iter(lambda:source.read(1048576),b''):digest.update(block)
                if digest.hexdigest()!=row['sha256']:raise ValueError(f"Research input changed: {row['path']}")
                verified.add(row['path'])
    for name in STEPS:ast.parse((HERE/name).read_text(encoding='utf-8'),filename=name)
    if args.check_only:
        print(f'Verified {len(verified)} distinct sources and {len(STEPS)} analysis steps; no files created.');return
    destination.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,AUDIT_OUTPUT_DIR=str(destination),AUDIT_STARTED_UTC=datetime.now(timezone.utc).isoformat(),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR=str(destination/'runtime_cache/matplotlib'))
    for name in STEPS:
        print('RUN',name,flush=True);subprocess.run([sys.executable,'-B',str(HERE/name)],cwd=ROOT,env=env,check=True)
    if args.null_minutes_each>0:
        for script,count in [('nested_profile_null.py',399),('participant_nested_null.py',199)]:
            stop=datetime.now(timezone.utc)+timedelta(minutes=args.null_minutes_each)
            subprocess.run([sys.executable,'-B',str(HERE/script),'--until-utc',stop.isoformat(),'--max-permutations',str(count)],cwd=ROOT,env=env,check=True)
        subprocess.run([sys.executable,'-B',str(HERE/'final_structural_audit.py')],cwd=ROOT,env=env,check=True)
        subprocess.run([sys.executable,'-B',str(HERE/'verify_report_claims.py')],cwd=ROOT,env=env,check=True)
        subprocess.run([sys.executable,'-B',str(HERE/'write_reports.py')],cwd=ROOT,env=env,check=True)
    print('Completed new result folder:',destination,flush=True)
if __name__=='__main__':main()
