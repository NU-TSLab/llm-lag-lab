"""Diagnose actual middle-to-low errors by exact probability-margin decomposition."""
import argparse
import json
import math
from pathlib import Path
from scipy.special import softmax
from run import HERE, SOURCE, Data, np, pd, sha, write
from common_audio_rule import Experiment, FEATURES, P, CASES, pooled

RULE='brief_nopause_2s_neutral_ratio'
MODES=['fusion_baseline',RULE]
ALL=31


def shapley(vals):
    result=np.zeros(5)
    for j in range(5):
        bit=1<<j
        for m in range(32):
            if m&bit:continue
            k=m.bit_count();w=math.factorial(k)*math.factorial(4-k)/math.factorial(5)
            result[j]+=w*(vals[m|bit]-vals[m])
    assert abs(result.sum()+vals[0]-vals[ALL])<1e-12
    return result


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    existing=HERE/'common_audio_rule/被験者別の判定.csv'
    paths=[existing,HERE/'tables/audio_inventory.csv',SOURCE/'energy_cache.npz',SOURCE/'input_snapshot.csv']
    hashes={p:sha(p) for p in paths};reference=pd.read_csv(existing).set_index(['scope','rule','participant_id'])
    e=Experiment();d=e.d;case=[];qrows=[];ats=[];alternatives=[];errors=0.;n_mid_scored=0
    for scope,splits in [('lopo',d.splits('all28')),('old20_new8',d.splits('old20_to_new8'))]:
        for n,(tr,te0) in enumerate(splits,1):
            te=tuple(int(i) for i in te0 if d.coarse[i]==1)
            if not te:continue
            tr=tuple(map(int,tr));outp,fix,affected,aa,z=e.predict(tr,te,detail=True);n_mid_scored+=len(te)
            ctrain=d.rows(tr);fc=e.feature_cache[tuple(sorted(tr))][0]
            # Alternative reference: per-question median of known middle subjects within this fold's training data.
            qs=np.arange(6);mtrain=ctrain[d.coarse[d.who[ctrain]]==1]
            mids=np.array([np.median(fc[mtrain[d.slots[mtrain]==q]],axis=0) for q in qs]);assert np.isfinite(mids).all()
            for i,subject in enumerate(te):
                pid=d.ids[subject]
                for mode in MODES:
                    v=outp[mode][i];pred=int(v.argmax());ref=reference.loc[(scope,mode,pid)];errors=max(errors,float(abs(v-ref[P].to_numpy(float)).max()))
                    assert pred==ref.pred
                    if pred!=0:continue
                    sl=slice(i*6,(i+1)*6);x=z['x'][sl].copy();cuts=affected[mode][sl]
                    assert np.array_equal(d.slots[z['ix'][sl]],qs)
                    x[cuts,4]=0
                    p=aa[mode][sl];r0,ww=pooled(p);w=ww[0];unweighted=p.mean(0);assert np.allclose(r0[0],v)
                    original=int(outp['fusion_baseline'][i].argmax())
                    h=dict(scope=scope,mode=mode,participant_id=pid,score=d.scores[subject],original_pred=['低','中','高'][original])
                    case.append(dict(**h,**dict(zip(P,v)),middle_minus_low=v[1]-v[0],
                              questions_middle_above_low=int(sum(p[:,1]>p[:,0])),uniform_pred=['低','中','高'][unweighted.argmax()],
                              uniform_middle_minus_low=unweighted[1]-unweighted[0]))
                    for q,rx in enumerate(z['ix'][sl]):
                        raw=d.raw[rx];base=d.reference[rx];qid=f'q{q+1}'
                        qrows.append(dict(**h,question=qid,human_content=CASES.get((pid,qid),'未確認'),
                                   **dict(zip(P,p[q])),middle_minus_low=p[q,1]-p[q,0],weight=w[q],contribution=w[q]*(p[q,1]-p[q,0]),
                                   raw_detected_onset_s=raw[0],baseline_detected_onset_s=base[0],
                                   raw_cont_s=raw[1],baseline_cont_s=base[1],raw_ratio=raw[2],baseline_ratio=base[2],
                                   sentence_difficulty=d.g['text'][rx,0],vocabulary_difficulty=d.g['text'][rx,1],
                                   normalized_onset_value=x[q,2],activity_s=z['activity'][i*6+q],ratio_gate_applied=bool(cuts[q])))
                    assert np.isclose(w@(p[:,1]-p[:,0]),v[1]-v[0])
                    for name,anchor in [('training_center',np.zeros((6,5))),('question_median_of_training_middle',mids.copy())]:
                        anchor[cuts,4]=0  # Freeze already applied correction gate.
                        marg=[];dyn=[];prob=[]
                        for bits in range(32):
                            use=np.array([(bits>>j)&1 for j in range(5)],bool)
                            xx=np.where(use,x,anchor);qq=softmax(xx@z['coef'].T+z['bias'],axis=1)
                            pp=pooled(qq)[0][0];prob.append(pp);marg.append(w@(qq[:,1]-qq[:,0]));dyn.append(pp[1]-pp[0])
                        assert np.allclose(prob[-1],v) and np.isclose(marg[-1],v[1]-v[0])
                        b=shapley(marg);c=shapley(dyn)
                        pref=np.zeros(5) if name=='training_center' else mids.mean(0)
                        for j,f in enumerate(FEATURES):
                            pp=prob[ALL^(1<<j)];delta=pp[1]-pp[0]
                            ats.append(dict(**h,reference=name,feature=f,base_margin_fixed_weights=marg[0],
                                contribution_fixed_weights=b[j],base_margin_dynamic_weights=dyn[0],contribution_dynamic_weights=c[j],
                                actual_final_margin=v[1]-v[0],reference_average_before_gate=pref[j]))
                            alternatives.append(dict(**h,reference=name,replaced_feature=f,new_middle_minus_low=delta,
                                new_pred=['低','中','高'][pp.argmax()],change_in_middle_minus_low=delta-(v[1]-v[0]),**dict(zip(P,pp))))
    assert n_mid_scored==12 and errors<1e-12
    f=pd.DataFrame(ats)
    wide=f.pivot(index=['scope','mode','participant_id','reference','base_margin_fixed_weights','actual_final_margin'],columns='feature',values='contribution_fixed_weights').reset_index()
    assert np.allclose(wide[FEATURES].sum(1)+wide.base_margin_fixed_weights,wide.actual_final_margin)
    write(out,'対象者別_中から低への誤判定.csv',case);write(out,'どの回答が低へ押したか.csv',qrows)
    write(out,'特徴別_中と低の最終確率差への寄与.csv',wide);write(out,'寄与の詳細.csv',ats)
    write(out,'特徴1つを基準値に置換した場合.csv',alternatives)
    assert all(sha(p)==h for p,h in hashes.items())
    (out/'validation.json').write_text(json.dumps(dict(cases_count=len(case),middle_participant_evaluation_count=n_mid_scored,
        reproduction_max_probability_difference=errors,n_feature_combinations_per_attribution=32,anchors=['training-scaled zero','per-question median of training middle'],
        attribution='Exact Shapley differences from neutral references for P(mid)-P(low), fixed existing aggregation weights primary; recalculated weights sensitivity. No causal claim about human comprehension. Gate frozen during replacement.',
        source_hashes_unchanged=True),ensure_ascii=False,indent=2))
    print(f'{len(case)} middle-to-low cases; exact attribution and probability reproduction checked ({errors:.3g})',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'middle_to_low_attribution');o=p.parse_args().out.resolve()
    if o==HERE or not o.is_relative_to(HERE):p.error('Output must stay under diagnosis/')
    run(o)
