"""Post-primary within-parent analysis; true parent is known for diagnosis only."""
from experiment import *
from sklearn.metrics import roc_auc_score


def main():
    f=pd.read_csv(OUT/'participant_predictions.csv');summary=[];individual=[]
    f=f[(f.stage=='fixed')&(f.weighting=='original3')&f.spec.isin(['k4','k5'])]
    for (scope,model,family,spec),z in f.groupby(['scope','model','family','spec']):
        mapping=np.array(SPECS[spec][1])
        for parent in range(3):
            children=np.flatnonzero(mapping==parent)
            if len(children)<2:continue
            b=z[z.truth==LABELS[parent]]
            if len(b)==0:continue
            p=b[[f'p_fine{i}' for i in children]].to_numpy(float);p=p/p.sum(1,keepdims=True)
            y=np.array([list(children).index(int(v)) for v in b.truth_fine]);pred=p.argmax(1)
            m=metrics(y,pred,len(children));auc=float(roc_auc_score(y,p[:,1])) if len(set(y))==2 else np.nan
            summary.append(dict(scope=scope,model=model,family=family,spec=spec,true_parent=LABELS[parent],
                children=json.dumps(children.tolist()),**m,auc_upper=auc,
                diagnostic_requires_true_parent=True))
            for j,(_,r) in enumerate(b.iterrows()):individual.append(dict(scope=scope,model=model,family=family,spec=spec,
                participant_id=r.participant_id,true_parent=LABELS[parent],official_score=r.official_score,
                conditional_truth=int(y[j]),conditional_prediction=int(pred[j]),upper_probability=float(p[j,1]),
                deployed_coarse_prediction=r.predicted))
    csv_new('supplement/within_parent_metrics.csv',summary);csv_new('supplement/within_parent_predictions.csv',individual)
    json_new('supplement/within_parent_protocol.json',dict(
        status='Exploratory diagnostic added after the primary results, no model refit or label change',
        goal='Distinguish poor within-parent discrimination from competition with other parent classes',
        rule='Restrict fixed-model fine probabilities to children of the TRUE parent and renormalize',
        caution='Uses true parent for diagnosis, NOT deployable unknown-person accuracy; AUC is descriptive with 9 or3 middle people, no significance claim'))
    print(pd.DataFrame(summary).query("family=='fusion' and true_parent=='中'")
        [['scope','model','spec','n','correct','accuracy','auc_upper']].to_string(index=False),flush=True)


if __name__=='__main__':main()
