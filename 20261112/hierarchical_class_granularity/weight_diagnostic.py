"""Post-primary exploratory check: separate within-class priors from coarse-class importance."""
from experiment import *


def main():
    json_new('supplement/weight_diagnostic_protocol.json',dict(
        status='Exploratory follow-up after primary results, not part of the primary pre-result comparison',
        purpose='Check if poor fine-bin prediction reflects within-coarse training-bin imbalance, while retaining original3 total class weights',
        C=.1,model='nominal',boundaries=MAIN,no_boundary_or_C_search=True,
        weight='N_answers / (3 * number_fine_bins_in_original_class * training_answer_count_in_fine_bin)',
        caution='Not an independently validated new method; no final model replacement'))
    d=Data();e=Experiment(d);rows=[];summary=[]
    for scope in ['all28_LOPO','old20_to_new8']:
        for fold,(train,test) in enumerate(d.splits(scope)):
            for family in FAMILIES:
                for spec in MAIN:
                    out=e.predict(train,family,'nominal',spec,.1,'within_coarse_balanced')
                    for person in test:
                        r=pool(out['p'][d.person_rows[person]],SPECS[spec][1])
                        rows.append(dict(scope=scope,family=family,spec=spec,participant_id=d.ids[person],
                            truth=LABELS[d.coarse[person]],predicted=LABELS[r['three'].argmax()],
                            truth_fine=int(d.labels[spec][person]),predicted_fine=int(r['fine'].argmax()),
                            p_low=r['three'][0],p_mid=r['three'][1],p_high=r['three'][2]))
    f=pd.DataFrame(rows)
    for (scope,family,spec),z in f.groupby(['scope','family','spec']):
        m=metrics([LABELS.index(x) for x in z.truth],[LABELS.index(x) for x in z.predicted]);fm=metrics(z.truth_fine,z.predicted_fine,len(SPECS[spec][1]))
        summary.append(dict(scope=scope,family=family,spec=spec,**m,fine_correct=fm['correct'],fine_accuracy=fm['accuracy']))
    csv_new('supplement/within_coarse_weight_predictions.csv',rows);csv_new('supplement/within_coarse_weight_metrics.csv',summary)
    csv_new('supplement/within_coarse_weight_fit_audit.csv',e.audits)
    assert all(r['converged'] for r in e.audits)
    print(pd.DataFrame(summary).query("family=='fusion'").to_string(index=False),flush=True)


if __name__=='__main__':main()
