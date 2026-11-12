"""Numerical consistency and link/source-integrity checks for this historical review."""
from build_figures import ROOT,OUT,sha,read,one,path,csv
import pandas as pd
import numpy as np
import json,re,ast


def main():
    checks=[]
    def check(name,value,**details):
        assert bool(value),(name,details)
        checks.append(dict(test=name,passed=True,**details))
    for r in pd.read_csv(OUT/'参照元一覧_ハッシュ照合.csv').itertuples():
        check('source_unchanged',sha(r.path)==r.sha256,path=r.path)
    f=pd.read_csv(OUT/'data/図1_評価条件別_3モデル比較.csv')
    for scope,expected in [('all28_LOPO',[14,22,23]),('old20_to_new8',[6,3,4])]:
        check('primary_reference_counts',f[f.scope==scope].correct.tolist()==expected,scope=scope)
    f=pd.read_csv(OUT/'data/図2_近傍243条件.csv')
    check('243_settings',len(f)==243 and f.correct.median()==20 and f.correct.min()==17 and f.correct.max()==23 and (f.correct==23).sum()==5)
    check('32_binary_settings',len(pd.read_csv(OUT/'data/補足_2択5項目の32条件.csv'))==32)
    f=pd.read_csv(OUT/'data/図3_基準音声補正.csv');check('baseline_correction_counts',f.correct.tolist()==[7,3,3,1,1,5])
    f=pd.read_csv(OUT/'data/図4_発話検出と分類.csv')
    check('measurement_F1_not_class_accuracy',np.allclose(f.speech_detection_f1,[.7729110216718267,.8757266870624304],atol=.001) and f.class_correct.tolist()==[23,11])
    check('audit_random24',f.n_audit_intervals.tolist()==[24,24])
    f=pd.read_csv(OUT/'data/図6_正則化をそろえた比較.csv');check('Q_C_matched_contrasts',f.correct.tolist()==[36,34,36,38,39,38])
    # Recalculate agreement of distinct target definitions, rather than treat it as model accuracy.
    p=pd.read_csv(ROOT/'20261112/estimation_method_study/comparisons/all_predictions.csv')
    p=p[(p.scope=='all28_LOPO')&(p.variant=='main:legacy_answer_lr:text:fixed')][['participant_id','truth']]
    q=pd.read_csv(ROOT/'20261109/two_hour_research_audit/labels/profiles.csv')
    q=q.merge(p,on='participant_id',validate='many_to_one')
    check('P_Q_agreement_71_of168',len(q)==168 and q.primary.eq(q.truth).sum()==71)
    check('mixed_content27_of28',q.groupby('participant_id').primary.nunique().gt(1).sum()==27)
    proxy=pd.read_csv(ROOT/'20261109/two_hour_research_audit/target_alignment/proxy_vs_content.csv')
    check('proxy_Q_agreement78_of140',len(proxy)==140 and proxy.proxy_label.eq(proxy.answer_label).sum()==78)
    e=read('改善悪化個人');z=e[(e.evaluation=='all28_LOPO')&(e.group=='rescued')]
    check('nine_rescues_seven_audio_reference_necessary',len(z)==9 and z.audio_values_necessary_for_rescue.sum()==7)
    for ext in ['png','pdf','svg']:
        z=list((OUT/'figures').glob('*.'+ext));check('seven_figures',len(z)==7,extension=ext)
        check('nonempty_figures',all(x.stat().st_size>1000 for x in z),extension=ext)
    for file in OUT.glob('*.md'):
        content=file.read_text()
        for target in re.findall(r'\]\(([^)]+)\)',content):
            if target.startswith('http'):continue
            check('markdown_link_exists',(ROOT/target if target.startswith('/') else file.parent/target).is_file(),file=file.name,target=target)
    for file in OUT.glob('*.py'):ast.parse(file.read_text(),filename=str(file))
    with path('確認結果.json').open('x',encoding='utf-8') as f:json.dump(dict(all_passed=True,checks=checks,
        interpretation='Numerical/link/source validation only, not independent scientific validation',
        existing_files_unchanged=True,no_new_model_training=True),f,ensure_ascii=False,indent=2)
    records=[]
    for file in sorted(OUT.rglob('*')):
        if file.is_file() and 'runtime_cache' not in file.parts:
            records.append(dict(path=str(file.relative_to(OUT)),bytes=file.stat().st_size,sha256=sha(file)))
    csv('成果物一覧_ハッシュ.csv',records)
    print('Review checks passed:',len(checks),'artifacts:',len(records),flush=True)


if __name__=='__main__':main()
