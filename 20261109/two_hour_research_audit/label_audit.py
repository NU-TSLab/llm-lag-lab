from common import *
from sklearn.metrics import cohen_kappa_score

STRICT={
 'q1':{'P006':'中','P009':'中','P017':'中','P024':'中'},
 'q2':{'P009':'低','P027':'低'},
 'q4':{'P006':'低','P007':'低','P012':'中'},
 'q5':{'P001':'低','P006':'低','P018':'低','P022':'低','P023':'低','P026':'低'},
 'q6':{'P007':'中','P012':'低','P028':'中'}}
TOLERANT={'q1':{'P003':'高'},'q3':{'P008':'高','P015':'高'},
 'q4':{'P014':'中','P023':'中','P027':'高'},'q5':{'P013':'高','P016':'高','P019':'高'}}

def main():
    d=Data();f=d.frame.copy();f['primary']=f.answer_label
    prior_path=ROOT/'20261023/oral_answer_content_audit/content_ratings_168.csv'
    prior=pd.read_csv(prior_path)
    f=f.merge(prior[['participant_id','question_id','content_label','review','reason']].rename(columns={'content_label':'prior_ai','review':'prior_review','reason':'prior_reason'}),on=['participant_id','question_id'],validate='one_to_one',sort=False)
    assert f.participant_id.tolist()==d.frame.participant_id.tolist()
    f['technical_strict']=f.primary;f['core_tolerant']=f.primary;diff=[]
    for profile,table in [('technical_strict',STRICT),('core_tolerant',TOLERANT)]:
        for q,items in table.items():
            for pid,value in items.items():
                ix=(f.participant_id==pid)&(f.question_id==q);assert ix.sum()==1
                old=f.loc[ix,'primary'].item();assert old!=value
                diff.append(dict(profile=profile,participant_id=pid,question_id=q,primary=old,alternative=value))
                f.loc[ix,profile]=value
    csv_new('labels/profiles.csv',f[['participant_id','question_id','cohort','primary','technical_strict','core_tolerant','prior_ai','review_required']])
    csv_new('labels/sensitivity_changes.csv',diff)
    audit=[]
    for q,g in [('all',f)]+list(f.groupby('question_id')):
        y=[LABELS.index(x) for x in g.primary];z=[LABELS.index(x) for x in g.prior_ai]
        audit.append(dict(question=q,n=len(g),agreement=float(np.mean(np.array(y)==z)),
            cohen_kappa=float(cohen_kappa_score(y,z,labels=[0,1,2])),weighted_kappa=float(cohen_kappa_score(y,z,labels=[0,1,2],weights='quadratic')),
            review_required=int(g.review_required.sum()),confusion_matrix=json.dumps(confusion_matrix(y,z,labels=[0,1,2]).tolist())))
    csv_new('labels/agreement_with_prior_ai.csv',audit)
    disagreement=f[f.primary!=f.prior_ai].copy();csv_new('labels/disagreements_for_review.csv',disagreement)
    csv_new('labels/primary_review_cases.csv',f[f.review_required])
    distributions=[]
    for profile in ['primary','technical_strict','core_tolerant','prior_ai']:
        for q,g in [('all',f)]+list(f.groupby('question_id')):
            counts=g[profile].value_counts();distributions.append(dict(profile=profile,question=q,**{k:int(counts.get(k,0)) for k in LABELS}))
    csv_new('labels/profile_distributions.csv',distributions)
    json_new('labels/validation.json',dict(original_primary_sha256=sha(SOURCE/'新規_回答内容ラベル168.csv'),prior_sha256=sha(prior_path),
        technical_strict_changes=len([x for x in diff if x['profile']=='technical_strict']),core_tolerant_changes=len([x for x in diff if x['profile']=='core_tolerant']),
        original_labels_modified=False,independent_human_interrater_reliability=False))
    print(pd.DataFrame(audit).to_string(index=False));print(pd.DataFrame(distributions).query("question=='all'").to_string(index=False))
if __name__=='__main__':main()
