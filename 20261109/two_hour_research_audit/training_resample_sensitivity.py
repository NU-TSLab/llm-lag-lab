"""Refit the entire fixed preprocessing+LR on bootstrapped old20, test the same added8.
Distribution is training-sample sensitivity, NOT a CI for independent future participants.
"""
from common import *
from participant_target_control import aggregate

def main():
    d=Data();actual_y=np.array([LABELS.index(x) for x in d.g['d'].true_label]);test=d.rows(d.new);audio=d.v[d.g['aidx']];normal=d.v[d.g['nidx']];rng=np.random.default_rng(2026110911);rows=[];personpred=[]
    specs=[('participant','text'),('participant','audio'),('participant','fusion'),('participant','fusion_activity'),
           ('answer','question_text'),('answer','question_fusion'),('answer','question_fusion_activity'),('answer','question_fusion_temporal5')]
    def fit_predict(sample,iteration):
        expanded=np.concatenate([d.person_rows[p] for p in sample]);floor=np.maximum(np.median(abs(normal[expanded]),axis=0)*.1,.001);core=(audio-normal)/(abs(normal)+floor)
        S=np.log1p(d.S);freq=np.log1p(10*d.N/np.maximum(d.S,.01))
        for q in range(6):
            tr=expanded[d.q[expanded]==q];ix=d.q==q;core[ix]-=np.median(core[tr],axis=0);S[ix]-=np.median(S[tr]);freq[ix]-=np.median(freq[tr])
        designs={'text':d.text,'audio':core,'fusion':np.c_[d.text,core],'fusion_activity':np.c_[d.text,core,S],
          'question_text':np.c_[d.Q,d.text],'question_fusion':np.c_[d.Q,d.text,core],
          'question_fusion_activity':np.c_[d.Q,d.text,core,S],'question_fusion_temporal5':np.c_[d.Q,d.text,core,S,freq]}
        fitted=[]
        for target,family in specs:
            y=actual_y if target=='participant' else d.y;x=designs[family];xx=make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(x[expanded]).transform(x)
            clf=classifier().fit(xx[expanded],y[expanded]);pp=clf.predict_proba(xx[test]);p=np.zeros((len(test),3));p[:,np.asarray(clf.classes_,int)]=pp
            if target=='participant':
                probability=np.array([aggregate(p[d.who[test]==person]) for person in d.new]);truth=np.array([actual_y[d.person_rows[person][0]] for person in d.new]);prediction=probability.argmax(1)
                for person,pr in zip(d.new,probability):personpred.append(dict(iteration=iteration,family=family,participant_id=d.ids[person],truth=LABELS[actual_y[d.person_rows[person][0]]],predicted=LABELS[pr.argmax()],p_low=pr[0],p_mid=pr[1],p_high=pr[2]))
            else:truth=d.y[test];prediction=p.argmax(1)
            row=dict(iteration=iteration,target=target,family=family,unique_training_people=len(set(sample)),**metric(truth,prediction));fitted.append(row)
        return fitted
    observed=fit_predict(tuple(d.old),0)
    expected={('participant','text'):6,('participant','audio'):3,('participant','fusion'):4,('participant','fusion_activity'):6,
      ('answer','question_text'):34,('answer','question_fusion'):28,('answer','question_fusion_activity'):30,('answer','question_fusion_temporal5'):35}
    assert all(r['correct']==expected[(r['target'],r['family'])] for r in observed)
    for iteration in range(1,1001):
        sample=tuple(rng.choice(d.old,len(d.old),replace=True));rows+=fit_predict(sample,iteration)
        if iteration%200==0:print('fixed training resample',iteration,flush=True)
    f=pd.DataFrame(rows);csv_new('training_resample/metrics.csv',f);csv_new('training_resample/observed.csv',observed);csv_new('training_resample/participant_predictions.csv',personpred)
    summary=[]
    for (target,family),z in f.groupby(['target','family']):
        baseline='text' if target=='participant' else 'question_text';base=f[(f.target==target)&(f.family==baseline)].set_index('iteration');delta=z.set_index('iteration').accuracy-base.accuracy
        summary.append(dict(target=target,family=family,iterations=len(z),mean_accuracy=float(z.accuracy.mean()),accuracy_p05=float(z.accuracy.quantile(.05)),accuracy_p95=float(z.accuracy.quantile(.95)),
          mean_delta_vs_text=float(delta.mean()),fraction_more_accurate=float((delta>0).mean()),fraction_equal=float((delta==0).mean()),fraction_less_accurate=float((delta<0).mean())))
    csv_new('training_resample/summary.csv',summary)
    md_new('training_resample/注意事項.md','旧20名から20名を復元抽出し、同じ人の6回答をまとめて重複学習する1,000回の訓練標本感度分析。基準相対差の分母・質問中央値・欠測補完・RobustScaler・LRを各標本で再学習。C=.1 balancedを固定し、設定探索は繰り返していない。追加8名は常に学習外だが、既に見た固定評価対象である。5〜95%点は訓練標本による分布で、未知参加者精度の信頼区間や成功確率ではない。最良反復・最良係数を採用しない。')
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main()
