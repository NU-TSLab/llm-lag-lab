"""Exact additive held-out LR logit decomposition; not a causal explanation of knowledge."""
from common import *

def main():
    d=Data();pred=pd.read_csv(OUT/'main/answer_predictions.csv');chosen=pd.read_csv(OUT/'main/selected_configs.csv')
    rows=[];terms=[];counter=[]
    family='question_fusion';names=['q1','q2','q3','q4','q5','q6','sentence','vocabulary','onset_relative','run_relative','ratio_relative']
    for scope in ['all28_LOPO','old20_to_new8']:
        base=pred[(pred.scope==scope)&(pred.stage=='nested')&(pred.family=='question_text')].set_index(['participant_id','question_id'])
        for fold,(train,test) in enumerate(d.splits(scope)):
            config=int(chosen[(chosen.scope==scope)&(chosen.family==family)&(chosen.nested==True)&(chosen.fold==fold)].chosen.iloc[0]);c,w=CONFIGS[config]
            x=d.matrix(train,family);tr=d.rows(train);te=d.rows(test);clf=classifier(c,w).fit(x[tr],d.y[tr]);p=clf.predict_proba(x[te]);scores=clf.decision_function(x[te])
            altered=x[te].copy();altered[:,-3:]=0;pn=clf.predict_proba(altered)
            for k,index in enumerate(te):
                pid=d.ids[d.who[index]];qid=f'q{d.q[index]+1}';truth=int(d.y[index]);win=int(p[k].argmax());text_pred=base.loc[(pid,qid)].predicted
                actual=pred[(pred.scope==scope)&(pred.stage=='nested')&(pred.family==family)&(pred.participant_id==pid)&(pred.question_id==qid)].iloc[0]
                assert np.allclose(p[k],[actual.p_low,actual.p_mid,actual.p_high])
                rival=int(np.argmax(np.where(np.arange(3)==truth,-np.inf,scores[k])));contrast=rival if win==truth else win
                beta=clf.coef_[contrast]-clf.coef_[truth];component=beta*x[index];intercept=float(clf.intercept_[contrast]-clf.intercept_[truth]);gap=float(scores[k,contrast]-scores[k,truth])
                assert np.isclose(component.sum()+intercept,gap,atol=1e-8)
                outcome='rescued' if text_pred!=LABELS[truth] and win==truth else 'harmed' if text_pred==LABELS[truth] and win!=truth else 'both_correct' if win==truth else 'both_wrong'
                raw=d.v[d.g['aidx'][index]];baseline=d.v[d.g['nidx'][index]]
                rows.append(dict(scope=scope,participant_id=pid,question_id=qid,cohort=d.frame.iloc[index].cohort,truth=LABELS[truth],text_predicted=text_pred,fusion_predicted=LABELS[win],outcome=outcome,
                   rival_class=LABELS[contrast],rival_minus_truth_logit=gap,intercept_contribution=intercept,question_contribution=float(component[:6].sum()),text_contribution=float(component[6:8].sum()),audio_contribution=float(component[8:].sum()),
                   neutral_audio_predicted=LABELS[pn[k].argmax()],neutral_audio_truth_probability=float(pn[k,truth]),fusion_truth_probability=float(p[k,truth]),
                   onset_seconds=float(raw[0]),run_seconds=float(raw[1]),internal_ratio=float(raw[2]),activity_seconds=float(d.S[index]),
                   baseline_onset=float(baseline[0]),baseline_run=float(baseline[1]),baseline_ratio=float(baseline[2]),
                   review_required=bool(d.frame.iloc[index].review_required),text=d.frame.iloc[index].transcript_original,C=c,class_weight=str(w)))
                for j,name in enumerate(names):terms.append(dict(scope=scope,participant_id=pid,question_id=qid,truth=LABELS[truth],contrast=LABELS[contrast],feature=name,scaled_value=float(x[index,j]),weight_difference=float(beta[j]),logit_contribution=float(component[j])))
                counter.append(dict(scope=scope,participant_id=pid,question_id=qid,truth=LABELS[truth],fusion_predicted=LABELS[win],audio_neutralized=LABELS[pn[k].argmax()]))
    csv_new('casebook/logit_decomposition.csv',rows);csv_new('casebook/feature_contributions.csv',terms);csv_new('casebook/audio_neutralization.csv',counter)
    md_new('casebook/解釈上の注意.md','重み差×入力の和は「誤クラス対正解クラス」の対数確率比に厳密に一致する。これは分類器内の計算理由であり、実際の知識や思考の原因ではない。音声を0へ置換する処理は学習側RobustScalerの中心へ戻す参考診断であり、自然な音声や別モデルのテキスト単独推定と同一ではない。相関特徴があるため単一特徴の係数を独立した因果効果と解釈しない。')
    print(pd.DataFrame(rows).groupby(['scope','outcome']).size().to_string())
if __name__=='__main__':main()
