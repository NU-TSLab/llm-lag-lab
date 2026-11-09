"""Isolate averaging probabilities vs averaging linear scores, without changing the fitted LR."""
from study import *

def main():
    d=FollowData();e=Engine(d);rows=[];checks=[]
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for train,test in d.splits(scope):
            tr=d.rows(train)
            for family in ['text','audio','fusion','fusion_activity']:
                x=d.matrix(train,family);clf=classifier().fit(x[tr],e.y[tr]);z=clf.decision_function(x);T=e.T(train,family);p=softmax(z,axis=1)
                assert np.allclose(p,e.raw(train,family),atol=1e-9)
                for person in test:
                    ix=d.person_rows[person];pr=p[ix];linear=z[ix];w=weights(pr,'confidence')
                    logits={'mean_logits':linear.mean(0),'confidence_logits':np.average(linear,axis=0,weights=w)}
                    probabilities={'uniform_probabilities':aggregate(pr,'uniform'),'confidence_probabilities':aggregate(pr)}
                    for name,value in logits.items():
                        probabilities[name]=softmax(value);probabilities[name+'_T']=softmax(value/T)
                        assert probabilities[name].argmax()==probabilities[name+'_T'].argmax()
                    # Exact linearity: averaging standardized features before a fixed linear LR
                    # equals averaging its logits (not retraining on participant-mean inputs).
                    averaged=clf.decision_function(x[ix].mean(0,keepdims=True))[0];assert np.allclose(averaged,linear.mean(0),atol=1e-10)
                    checks.append(dict(scope=scope,family=family,participant_id=d.ids[person],linearity_error=float(abs(averaged-linear.mean(0)).max())))
                    for method,pp in probabilities.items():rows.append(dict(scope=scope,family=family,method=method,participant_id=d.ids[person],truth=LABELS[e.py[person]],predicted=LABELS[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2]))
    frame=pd.DataFrame(rows);metrics=[]
    for key,z in frame.groupby(['scope','family','method']):
        yy=np.array([LABELS.index(v) for v in z.truth]);pp=z[['p_low','p_mid','p_high']].to_numpy();metrics.append(dict(zip(['scope','family','method'],key),**metric(yy,pp.argmax(1)),**probabilistic_metrics(yy,pp)))
    csv_new('pooling/predictions.csv',frame);csv_new('pooling/metrics.csv',metrics);csv_new('pooling/linearity_checks.csv',checks)
    md_new('pooling/解釈.md','同じ学習済みLRについて、確率を平均する場合と、softmax前の線形スコアを平均する場合を比較した。後者は同じ尺度変換後の特徴値を平均して同じ分類器へ入力することと一致する。参加者平均特徴でモデルを学習し直す実験とは別。平均logitの温度だけ変えてもargmaxは不変。確率の幾何平均に相当するが、6回答の独立性を仮定した確率の積とは主張せず、平均スコアで計算した。')
    print(pd.DataFrame(metrics).query("scope=='old20_to_new8' and family=='fusion'")[['method','correct','n','nll','brier']].to_string(index=False))
if __name__=='__main__':main()
