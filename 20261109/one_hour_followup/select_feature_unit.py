from study import *
from run_feature_unit import REPRESENTATIONS

def main():
    d=FollowData();pred=pd.read_csv(OUT/'unit/predictions.csv');choice=pd.read_csv(OUT/'unit/choices.csv');rows=[];chosen=[]
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for fold,(train,test) in enumerate(d.splits(scope)):
            for selector,families in [('text_best_unit',['text']),('fusion_best_unit',['fusion']),('choose_text_or_fusion',['text','fusion'])]:
                z=choice[(choice.scope==scope)&(choice.fold==fold)&choice.family.isin(families)].copy();z['order']=[families.index(f)*len(REPRESENTATIONS)+REPRESENTATIONS.index(r) for f,r in zip(z.family,z.representation)]
                winner=z.sort_values(['inner_f1','inner_balanced_accuracy','inner_accuracy','order'],ascending=[False,False,False,True]).iloc[0]
                pp=pred[(pred.scope==scope)&(pred.stage=='nested')&(pred.family==winner.family)&(pred.representation==winner.representation)&pred.participant_id.isin([d.ids[p] for p in test])].copy()
                assert len(pp)==len(test);pp['selector']=selector;rows+=pp.to_dict('records');chosen.append(dict(scope=scope,fold=fold,selector=selector,family=winner.family,representation=winner.representation,config=int(winner.config)))
    frame=pd.DataFrame(rows);metrics=[]
    for key,z in frame.groupby(['scope','selector']):
        yy=np.array([LABELS.index(v) for v in z.truth]);pp=z[['p_low','p_mid','p_high']].to_numpy();metrics.append(dict(zip(['scope','selector'],key),**metric(yy,pp.argmax(1)),**probabilistic_metrics(yy,pp)))
    csv_new('unit/selected_predictions.csv',frame);csv_new('unit/selected_choices.csv',chosen);csv_new('unit/selected_metrics.csv',metrics)
    print(pd.DataFrame(metrics).to_string(index=False))
if __name__=='__main__':main()
