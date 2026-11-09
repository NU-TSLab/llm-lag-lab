"""Final independent assertions and immutable-output inventory in the new folder."""
from study import *
from datetime import datetime, timezone
import ast
import re


def main():
    protected = pd.read_csv(OUT / 'protected_before.csv')
    assert all(sha(row.path) == row.sha256 for row in protected.itertuples())
    for path in HERE.glob('*.py'):
        ast.parse(path.read_text(), filename=str(path))
    doc = (OUT / '追加1時間_検証報告.md').read_text()
    for link in re.findall(r'!\[[^]]*\]\(([^)]+)\)', doc):
        assert (OUT / link).is_file()
    counts = pd.read_csv(OUT / 'trace/stage_metrics.csv')
    names = ['A_confidence_probability', 'B_uniform_probability', 'C_uniform_linear_score',
             'D_train_person_mean_answer_scale', 'E_train_person_mean_person_scale']
    subset = counts[counts.scope == 'old20_to_new8'].set_index('stage')
    assert subset.loc[names].correct.tolist() == [4, 4, 5, 5, 6]
    agg = pd.read_csv(OUT / 'aggregation/predictions.csv')
    text = agg[(agg.scope == 'old20_to_new8') & (agg.family == 'text') &
               (agg.method == 'confidence') & ~agg.calibrated]
    person = pd.read_csv(OUT / 'unit/predictions.csv')
    person = person[(person.scope == 'old20_to_new8') & (person.family == 'fusion') &
                    (person.stage == 'fixed') & (person.representation == 'person_mean')]
    correct_ids = lambda f: set(f[f.truth == f.predicted].participant_id)
    assert len(correct_ids(text)) == 6 and correct_ids(text) == correct_ids(person)
    margin = pd.read_csv(OUT / 'feasibility/separation_certificates.csv')
    assert len(margin) == 3 and (margin.upper_margin_bound < 0).all()
    repeat = json.loads((OUT / 'repeated/validation.json').read_text())
    extra = json.loads((OUT / 'repeated/additional_validation.json').read_text())
    assert repeat['completed_repeats'] == extra['completed_repeats']
    assert len(list((OUT / 'figures').glob('*.png'))) == 6
    csv_new('verification/new_output_sha256.csv', [
        dict(path=str(p.relative_to(OUT)), bytes=p.stat().st_size, sha256=sha(p))
        for p in sorted(OUT.rglob('*'))
        if p.is_file() and 'runtime_cache' not in p.parts
    ])
    json_new('verification/final_seal.json', dict(utc=datetime.now(timezone.utc).isoformat(),
        protected_files_unchanged=len(protected), scripts_parsed=True,
        recovered_six_same_as_original_text=True, six_figures_present=True,
        repeats=repeat['completed_repeats'], mathematical_certificates_checked=3,
        note='Output inventory excludes transient runtime font cache; original files remain unchanged.'))
    print('Final seal passed:', len(protected), 'protected files;', repeat['completed_repeats'], 'repeats; 6 figures')


if __name__ == '__main__':
    main()
