from study import *
import re

def main():
    d=FollowData();e=Engine(d);train=tuple(d.old);tr=d.rows(train);x=d.matrix(train,'fusion');clf=classifier().fit(x[tr],e.y[tr]);p=clf.predict_proba(x);z=clf.decision_function(x);rows=[];person=[]
    for pid in ['P002','P012','P022','P025']:
        who=d.people[pid];ix=d.person_rows[who];truth=int(e.py[who]);raw=p[ix];w0=weights(raw,'confidence');w1=weights(raw,'cap025');wu=weights(raw,'uniform');nonanswer=[]
        for k,index in enumerate(ix):
            text=d.frame.iloc[index].transcript_original;flag=bool(re.search(r'分から|わから|わかん|覚えて.{0,3}(ない|ません)|忘れ|知りません',str(text)));nonanswer.append(flag)
            rows.append(dict(participant_id=pid,question_id=f'q{d.q[index]+1}',person_truth=LABELS[truth],answer_predicted=LABELS[raw[k].argmax()],p_low=raw[k,0],p_mid=raw[k,1],p_high=raw[k,2],
              confidence_weight=w0[k],capped_weight=w1[k],uniform_weight=wu[k],activity_seconds=d.S[index],nonanswer_phrase=flag,text=text))
        for rule in ['confidence','cap025','uniform']:
            probability=aggregate(raw,rule);w=weights(raw,rule);person.append(dict(participant_id=pid,truth=LABELS[truth],rule=rule,predicted=LABELS[probability.argmax()],truth_probability=float(probability[truth]),nonanswer_weight_sum=float(w[np.asarray(nonanswer)].sum())))
        probability=softmax(z[ix].mean(0));person.append(dict(participant_id=pid,truth=LABELS[truth],rule='mean_logits',predicted=LABELS[probability.argmax()],truth_probability=float(probability[truth]),nonanswer_weight_sum=np.nan))
    csv_new('cases/answer_weights.csv',rows);csv_new('cases/decisions.csv',person)
    print(pd.DataFrame(person).to_string(index=False))
if __name__=='__main__':main()
