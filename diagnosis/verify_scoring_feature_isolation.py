"""Metamorphic audit: changing held-out data cannot affect grade calibration or feature selection."""
from pathlib import Path
import json
import search_score_features_classifiers as s
from search_score_features_classifiers import np,EDGES,METHODS,MODS

OUT=s.HERE/'scoring_feature_isolation.json'


def small_snapshot(study,tr,te):
    study.fold_sources.clear()
    _,per,pc,score=study.prepared(tr)
    out={}
    for m,raw in score.items():
        y=np.searchsorted(EDGES,np.round(raw,10),side='right')
        rr={mode:study.recipes(tr,per,pc,raw,mode) for mode in MODS}
        out[m]=(raw[tr],y[tr],rr)
    return out


def eq(a,b):
    for m in METHODS:
        np.testing.assert_allclose(a[m][0],b[m][0],rtol=0,atol=1e-12)
        assert np.array_equal(a[m][1],b[m][1])
        for mode in MODS:
            r,h,g=a[m][2][mode];z,k,f=b[m][2][mode]
            assert r==z
            np.testing.assert_allclose(h,k,rtol=0,atol=1e-12,equal_nan=True)
            np.testing.assert_allclose(g,f,rtol=0,atol=1e-12,equal_nan=True)


def main():
    assert not OUT.exists()
    study=s.Study((('LR',.1),),list(METHODS))
    d=study.d
    audits=[]
    for i in [1,5,14,21,25,27]:
        tr=[x for x in range(28) if x!=i];te=[i]
        original=small_snapshot(study,tr,te)
        saved=study.x[i].copy()
        a=d.person_rows[i]
        row_parts=(study.aud,study.bas,study.sem)
        backup=[q[a].copy() for q in row_parts]
        # Strong perturbation of score responses and candidate feature values
        # in the held-out participant, without making edits to any source.
        study.x[i]=1-saved
        for q in row_parts:
            q[a]=np.where(np.isfinite(q[a]),11*q[a]+3,np.nan)
        manipulated=small_snapshot(study,tr,te)
        eq(original,manipulated)
        study.x[i]=saved
        for q,z in zip(row_parts,backup):
            q[a]=z
        for j in (tr[0],tr[-1]):
            inner=[v for v in tr if v!=j]
            before=small_snapshot(study,inner,[j])
            bit=study.x[j].copy();study.x[j]=1-bit
            after=small_snapshot(study,inner,[j])
            eq(before,after)
            study.x[j]=bit
        audits.append(d.ids[i])
    (OUT).write_text(json.dumps(dict(outer_participants=audits,inner_heldout_grade_checks=len(audits)*2,
        scoring_methods=list(METHODS),feature_recipes=list(s.RECIPES),
        checks=['unchanged train scores and labels','unchanged feature rankings in both provenance cohorts',
                'unchanged selected columns for all three modalities'],all_passed=True),ensure_ascii=False,indent=2))
    print('independence tests passed for',audits)


if __name__=='__main__':main()
