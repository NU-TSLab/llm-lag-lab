from common import *
from sklearn.model_selection import StratifiedGroupKFold

def main():
    d=Data();families=['question_text','question_fusion','question_fusion_activity','question_fusion_temporal5'];rows=[];choices=[];start=time.monotonic()
    for repeat in range(30):
        outer=StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=20261109+repeat)
        predictions={f:np.zeros((168,3)) for f in families}
        for fold,(tr,te) in enumerate(outer.split(np.zeros(168),d.y,d.who)):
            train=tuple(sorted(set(d.who[tr])));test=tuple(sorted(set(d.who[te])));assert not set(train)&set(test)
            inner=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=20261109+repeat*4+fold)
            inner_splits=[(tuple(sorted(set(d.who[tr[ii]]))),tuple(sorted(set(d.who[tr[jj]])))) for ii,jj in inner.split(np.zeros(len(tr)),d.y[tr],d.who[tr])]
            e=Evaluator(d,d.y)
            for family in families:
                scored=[]
                for config in range(len(CONFIGS)):
                    yy=[];pp=[]
                    for itrain,itest in inner_splits:
                        p=e.prob(itrain,itest,family,config);yy.extend(d.y[d.rows(itest)]);pp.extend(p.argmax(1))
                    mm=metric(yy,pp);scored.append((mm['macro_f1'],mm['balanced_accuracy'],mm['accuracy'],-config,config))
                selected=max(scored)[-1];ix=d.rows(test);predictions[family][ix]=e.prob(train,test,family,selected)
                choices.append(dict(repeat=repeat+1,fold=fold,family=family,config=selected,train_people=';'.join(d.ids[i] for i in train),test_people=';'.join(d.ids[i] for i in test)))
        for family,p in predictions.items():
            mm=metric(d.y,p.argmax(1));rows.append(dict(repeat=repeat+1,family=family,**mm))
        if (repeat+1)%5==0:print(f'repeated group CV {repeat+1}/30, {time.monotonic()-start:.1f}s',flush=True)
    table=pd.DataFrame(rows);summary=[]
    base=table[table.family=='question_text'].set_index('repeat')
    for family,g in table.groupby('family'):
        z=g.set_index('repeat');delta=z.accuracy-base.accuracy
        summary.append(dict(family=family,accuracy_mean=float(z.accuracy.mean()),accuracy_sd=float(z.accuracy.std()),accuracy_min=float(z.accuracy.min()),accuracy_max=float(z.accuracy.max()),
            f1_mean=float(z.macro_f1.mean()),f1_sd=float(z.macro_f1.std()),n_repeats_more_accurate_than_text=int((delta>0).sum()),n_repeats_equal_text=int((abs(delta)<1e-12).sum()),
            warning='Repeated splits reuse the same28 people. Ranges and SD are not independent-sample confidence intervals or probabilities of future success.'))
    csv_new('repeated_cv/metrics.csv',table);csv_new('repeated_cv/choices.csv',choices);csv_new('repeated_cv/summary.csv',summary)
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main()
