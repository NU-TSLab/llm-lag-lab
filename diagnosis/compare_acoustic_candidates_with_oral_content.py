"""Check whether acoustic candidates track previously graded answer content."""
import json

from scipy.stats import rankdata
import search_score_features_classifiers as s
from search_score_features_classifiers import np,pd,write

OLD_LABELS=s.ROOT/'20261109/answer_label_independent_trial/outputs/run_ucqyxsb4/新規_回答内容ラベル168.csv'
OUT=s.HERE/'scoring_acoustics_vs_oral_grades'
FEATURES=['flux','post2_speech_ratio','run_median','onset','ratio']
CRITERIA=['answer_score','concept_coverage','reference_similarity']
ID=['participant_id','question_id']


def residual_rank(g,x,which):
    v=rankdata(g[x].to_numpy())
    if not which:return v-v.mean()
    cov=np.column_stack([np.ones(len(v)),*[pd.get_dummies(g[k],drop_first=True).to_numpy(float) for k in which]])
    return v-cov@np.linalg.lstsq(cov,v,rcond=None)[0]


def compare(g,x,y,controls=[]):
    g=g[np.isfinite(g[x])&np.isfinite(g[y])];n=len(g)
    if n<6:return n,np.nan
    u=residual_rank(g,x,controls);v=residual_rank(g,y,controls)
    den=np.linalg.norm(u)*np.linalg.norm(v)
    return n,(float(u@v/den) if den>1e-12 else np.nan)


def main():
    if OUT.exists():raise FileExistsError(OUT)
    x=pd.read_csv(s.AUDIO/'answer_features_168.csv',usecols=ID+FEATURES)
    y=pd.read_csv(OLD_LABELS,usecols=ID+['answer_score','cohort'])
    z=pd.read_csv(s.SEM,usecols=ID+['concept_coverage','reference_similarity'])
    a=x.merge(y,on=ID,validate='one_to_one').merge(z,on=ID,validate='one_to_one')
    assert len(a)==168 and a.participant_id.nunique()==28 and set(a.answer_score)=={0,1,2}
    rows=[]
    for f in FEATURES:
        for y in CRITERIA:
            for g,d in [('全28名',a),*a.groupby('cohort')]:
                for q,b in [('全設問',d),*d.groupby('question_id')]:
                    settings=[('無調整',[])];
                    if q=='全設問':settings.extend([('設問を調整',['question_id']),
                        ('話者と設問を調整',['participant_id','question_id'])])
                    for mode,controls in settings:
                        n,r=compare(b,f,y,controls)
                        rows.append(dict(feature=f,target=y,cohort=g,question=q,adjustment=mode,n=n,rank_correlation=r))
    OUT.mkdir();write(OUT,'音声候補と回答内容の順位相関.csv',rows)
    (OUT/'検証.json').write_text(json.dumps(dict(note='Past oral grades are provisional, not an independent gold standard. Multiple comparisons are descriptive and rows repeat speakers.'),ensure_ascii=False))


if __name__=='__main__':main()
