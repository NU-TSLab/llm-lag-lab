"""Check diagnostic feature contributions over up to200 relevant saved splits per case."""
from analyze import *


def main():
    start=time.monotonic();z=np.load(HERE/'predictions_and_models.npz');test=z['test_people'];train=z['train_people'];prob=z['probabilities'];pred=prob.argmax(-1)
    ids=list(z['person_ids']);truth=z['truth'];d=Data();people=pd.read_csv(HERE/'participant_stability.csv')
    worst=people[people.family=='fusion'].sort_values(['error_rate','participant_id'],ascending=[False,True]).participant_id.head(4).tolist()
    pairs=pd.read_csv(HERE/'rescue_harm_by_person.csv').query("comparison=='fusion_vs_text'")
    harm=pairs.sort_values(['harm_rate','participant_id'],ascending=[False,True]).participant_id.iloc[0]
    rescue=pairs.sort_values(['rescue_rate','participant_id'],ascending=[False,True]).participant_id.head(2).tolist()
    targets=list(dict.fromkeys(worst+[harm]+rescue));rng=np.random.default_rng(2026111269);rows=[]
    for pid in targets:
        i=ids.index(pid);runs,positions=np.where(test==i);y=int(truth[i]);bad=pred[runs,2,positions]!=y
        mode='wrong' if pid in worst else 'harmed' if pid==harm else 'rescued'
        flag=bad if mode=='wrong' else bad&(pred[runs,0,positions]==y) if mode=='harmed' else ~bad&(pred[runs,0,positions]!=y)
        valid=np.flatnonzero(flag);selected=np.sort(rng.choice(valid,size=min(200,len(valid)),replace=False))
        for index in selected:
            b=int(runs[index]);j=int(positions[index]);competitor=int(pred[b,2,j] if mode!='rescued' else pred[b,0,j])
            X=d.matrix(tuple(train[b]),'fusion')[d.person_rows[i]];B=z['coefficients_scaled'][b,2];inter=z['intercepts_scaled'][b,2];values={}
            for mask in range(8):
                xx=X.copy()
                for k in range(3):
                    if not mask&(1<<k):xx[:,k+2]=0
                rr=pool(softmax(xx@B.T+inter,axis=1),[0,1,2]);qq=rr['three'];values[mask]=float(qq[y]-qq[competitor])
                if mask==7:assert np.allclose(qq,prob[b,2,j],atol=1e-10)
            total=0
            for k,feature in enumerate(['発声待ち時間','平均連続発話時間','内部発話割合']):
                val=sum(math.factorial(mask.bit_count())*math.factorial(2-mask.bit_count())/6*(values[mask|(1<<k)]-values[mask]) for mask in range(8) if not mask&(1<<k))
                total+=val;rows.append(dict(participant_id=pid,case_type=mode,trial=b+1,truth=LABELS[y],competing=LABELS[competitor],feature=feature,contribution=val))
            assert np.isclose(total,values[7]-values[0]);d.matrices.clear()
        print(pid,mode,'sampled',len(selected),'of',len(valid),'matching splits',flush=True)
    f=pd.DataFrame(rows);csv_new('repeated_audio_attribution.csv',f);out=[]
    for (pid,kind,feature),b in f.groupby(['participant_id','case_type','feature']):
        out.append(dict(participant_id=pid,case_type=kind,feature=feature,splits=len(b),mean_contribution=b.contribution.mean(),median_contribution=b.contribution.median(),
            positive_fraction=(b.contribution>0).mean(),negative_fraction=(b.contribution<0).mean(),p025=b.contribution.quantile(.025),p975=b.contribution.quantile(.975)))
    csv_new('repeated_audio_attribution_summary.csv',out)
    json_new('repeated_attribution_validation.json',dict(max_splits_per_person=200,diagnostic_people=len(targets),
        selected_by='diagnostic wrong/harm/rescue state then fixed-seed random sample of matching saved splits',
        all_full_probabilities_and_shapley_sums_verified=True,no_new_model_fits=True,seconds=time.monotonic()-start,
        caution='Conditional diagnostic, not a performance estimate, psychological explanation or causal effect.'))
    print(pd.DataFrame(out).to_string(index=False))


if __name__=='__main__':main()
