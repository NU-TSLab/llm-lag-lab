"""Compare distinct observed targets, without treating disagreement as scoring error."""
from common import *
from scipy.stats import spearmanr

def main():
    d=Data();score=pd.read_csv(OUT/'score_regression/official_scores.csv').set_index('participant_id')
    person=d.frame[['participant_id','cohort','answer_score']].groupby(['participant_id','cohort']).answer_score.mean().reset_index().rename(columns={'answer_score':'mean_content_score'})
    person['official_paper_score']=person.participant_id.map(score.official_score);rng=np.random.default_rng(2026110906);rows=[]
    for scope,z in [('all28',person),('old20',person[person.cohort=='old20']),('new8',person[person.cohort=='new8'])]:
        x=z.mean_content_score.to_numpy();y=z.official_paper_score.to_numpy();rho=float(spearmanr(x,y).statistic);boot=[]
        for _ in range(3000):
            ix=rng.integers(0,len(z),len(z))
            if len(set(x[ix]))>1 and len(set(y[ix]))>1:boot.append(float(spearmanr(x[ix],y[ix]).statistic))
        null=np.array([float(spearmanr(x,rng.permutation(y)).statistic) for _ in range(9999)])
        rows.append(dict(scope=scope,n_people=len(z),spearman_rho=rho,bootstrap_low=float(np.quantile(boot,.025)),bootstrap_high=float(np.quantile(boot,.975)),two_sided_permutation_p=float((1+(abs(null)>=abs(rho)-1e-12).sum())/10000),usable_bootstrap=len(boot)))
    csv_new('target_alignment/person_mean_content_vs_score.csv',person);csv_new('target_alignment/correlations.csv',rows)
    spec=importlib.util.spec_from_file_location('readonly_paper_alignment',ROOT/'20261023/oral_answer_paper_proxy/evaluate.py');paper=importlib.util.module_from_spec(spec);spec.loader.exec_module(paper)
    records,discrepancy=paper.load_paper();proxy=paper.make_labels(records);eligible=proxy[proxy.primary_eligible][['participant_id','question_id','proxy_label']]
    merged=d.frame.merge(eligible,on=['participant_id','question_id'],validate='one_to_one');cm=confusion_matrix(merged.proxy_label,merged.answer_label,labels=LABELS)
    csv_new('target_alignment/proxy_vs_content.csv',merged[['participant_id','question_id','cohort','proxy_label','answer_label']])
    json_new('target_alignment/summary.json',dict(person_vs_answer_agreement=int((d.g['d'].true_label.to_numpy()==d.frame.answer_label.to_numpy()).sum()),n_answers=168,
       paper_proxy_vs_content_agreement=int(np.trace(cm)),paper_proxy_n=len(merged),paper_proxy_vs_content_cm=cm.tolist(),score_csv_discrepancies=discrepancy,
       warning='These targets measure different aspects. Agreement is not interrater reliability. Q3 has no directly corresponding paper item and is not assigned a paper proxy.'))
    print(pd.DataFrame(rows).to_string(index=False));print('proxy agreement',np.trace(cm),len(merged),flush=True)
if __name__=='__main__':main()
