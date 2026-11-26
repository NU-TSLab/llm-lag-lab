"""Replay fixed models with user-supplied onset intervals; do not relabel or refit preprocessing."""
import argparse
import json
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from scipy.special import softmax
from sklearn.preprocessing import RobustScaler
from common_audio_rule import Experiment, LABELS, P, pooled
from run import HERE, SOURCE, np, pd, sha, write, ex

RANGES={'P025':{'q2':{'first_voice':(.40,.60),'content':(6.0,6.2)},
                'q6':{'first_voice':(.80,1.10),'content':(3.8,4.0)}},
        'P026':{'q2':{'first_voice':(6.0,6.2),'content':(6.0,6.2)}}}


def spans_from_frozen_vad(d,index):
    r=d.feature_adapter;c=ex.a.WIN;db=d.g['db'][index]
    level=max(d.g['qlo'][index]+c['alpha']*(d.g['qhi'][index]-d.g['qlo'][index]),d.g['peaks'][index]-c['cap_db'])+c['shift_db']
    b=db>level
    for s,t in r.m.spans(b):
        if t-s<round(c['min_speech_seconds']/.01):b[s:t]=False
    for s,t in r.m.spans(~b):
        if s>0 and t<len(b) and t-s<round(c['gap_seconds']/.01):b[s:t]=True
    return [(s/100,t/100) for s,t in r.m.spans(b)]


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    prior=HERE/'tables/participant_predictions.csv'
    sources=[prior,SOURCE/'recording_map.csv',SOURCE/'energy_cache.npz',SOURCE/'input_snapshot.csv']
    before={p:sha(p) for p in sources};ref=pd.read_csv(prior)
    ref=ref[ref.scope.isin(['lopo','old20_new8']) & ref.model.eq('fusion')].set_index(['scope','model','participant_id'],verify_integrity=True)
    e=Experiment();d=e.d;anchors=[];segments=[];changes=[];summary=[];gridrows=[];response=[];errors=0.
    for name,values in RANGES.items():
        i=d.ids.index(name)
        for q,obs in values.items():
            ai=d.person_rows[i][int(q[1:])-1];index=d.map.answer.iloc[ai]
            spans=spans_from_frozen_vad(d,index);latency=d.raw[ai,0]
            assert np.isclose(spans[0][0],latency)
            first=obs['first_voice'];content=obs['content']
            anchors.append(dict(participant_id=name,question=q,detector_onset_s=latency,baseline_detector_onset_s=d.reference[ai,0],
                         human_first_lo=first[0],human_first_hi=first[1],human_content_lo=content[0],human_content_hi=content[1],
                         detector_within_first_voice=bool(first[0]<=latency<=first[1]),
                         content_minus_detector_lo_s=content[0]-latency,content_minus_detector_hi_s=content[1]-latency))
            for n,(s,t) in enumerate(spans,1):
                if s>content[1]+1:break
                segments.append(dict(participant_id=name,question=q,span=n,vad_begin_s=s,vad_end_s=t,n_seconds=t-s,
                    is_before_human_first=bool(t<first[0]),overlaps_human_content_start=bool(s<=content[1] and t>=content[0])))

        scopes=[('lopo',tuple(j for j in range(28) if j!=i))]
        if i in d.new:scopes.append(('old20_new8',tuple(map(int,d.old))))
        for scope,train in scopes:
            _,_,_,_,res=e.predict(train,(i,),detail=True)
            ix=e.rows((i,));tr=d.rows(train);orig=d.raw[ix,0];baseline=d.reference[ix,0];prob=res['pf'];x=res['x'];beta=res['coef'][:,2]
            old,ow=pooled(prob);old=old[0];ow=ow[0];true=d.coarse[i]
            row=ref.loc[(scope,'fusion',name)];errors=max(errors,float(abs(row[P].to_numpy(float)-old).max()));assert row.pred==old.argmax()
            floor=max(.1*np.median(abs(d.reference[tr,0])),.001)
            rel=(d.raw[:,0]-d.reference[:,0])/(abs(d.reference[:,0])+floor)
            q_cent=np.array([np.median(rel[tr[d.slots[tr]==k]]) for k in range(6)])
            rel-=q_cent[d.slots];scaler=RobustScaler().fit(rel[tr,None]);std=scaler.transform(rel[ix,None])[:,0]
            assert np.allclose(std,x[:,2],rtol=0,atol=1e-12)
            slope=1/((abs(baseline)+floor)*scaler.scale_[0]);logits=res['logits']

            def predict(replacement):
                # Replace only the detected onset for listed answers. All train-fitted stats, baseline audio,
                # other features (even ones derived from the same VAD mask), and coefficients stay unchanged.
                rv=orig.copy()
                for q,v in replacement.items():rv[int(q[1:])-1]=v
                ps=softmax(logits+(rv-orig)[:,None]*slope[:,None]*beta,axis=1)
                p,w=pooled(ps);fixp=ow@ps
                return p[0],fixp,ps,w[0]

            work=[('as_detected',tuple())]+[(meaning,items) for meaning in ('first_voice','content')
                       for length in range(1,len(values)+1) for items in combinations(values,length)]
            for mode,items in work:
                setting=';'.join(items) or 'なし';info=dict(participant_id=name,scope=scope,mode=mode,replaced=setting,truth=LABELS[true])
                center={q:sum(values[q][mode])/2 for q in items}
                if len(items):
                    grids=[]
                    for q in items:
                        lo,hi=values[q][mode];grids.append(np.arange(round(100*lo),round(100*hi)+1)/100)
                else:grids=[]
                counts=Counter();fixed_counts=Counter();extent=[];midgap=[]
                for t in product(*grids):
                    zz=dict(zip(items,t));p,p0,_,_=predict(zz);winner=LABELS[p.argmax()];fwin=LABELS[p0.argmax()]
                    counts[winner]+=1;fixed_counts[fwin]+=1;extent.append(p[1]);midgap.append(p[1]-p[0]);
                    gridrows.append(dict(**info,q2_s=zz.get('q2',orig[1]),q6_s=zz.get('q6',orig[5]),pred=winner,fixed_weight_pred=fwin,**dict(zip(P,p))))
                pp,pfix,a,w=predict(center)
                summary.append(dict(**info,n_grid=sum(counts.values()),pred_at_center=LABELS[pp.argmax()],fixed_weight_pred_at_center=LABELS[pfix.argmax()],
                    center_q2_s=center.get('q2',orig[1]),center_q6_s=center.get('q6',orig[5]),
                    mid_prob_min=min(extent),mid_prob_max=max(extent),mid_minus_low_min=min(midgap),mid_minus_low_max=max(midgap),
                    n_low=counts['低'],n_mid=counts['中'],n_high=counts['高'],n_mid_fixed_weights=fixed_counts['中'],
                    p_middle_gain_from_original=pp[1]-old[1],**dict(zip(P,pp))))
                for qid in items:
                    j=int(qid[1:])-1
                    response.append(dict(**info,question=qid,used_onset_s=center[qid],original_onset_s=orig[j],
                        original_weight=ow[j],new_weight=w[j],original_p_mid=prob[j,1],new_p_mid=a[j,1],
                        original_p_low=prob[j,0],new_p_low=a[j,0],original_p_high=prob[j,2],new_p_high=a[j,2]))
            for q in values:
                j=int(q[1:])-1
                changes.append(dict(participant_id=name,scope=scope,question=q,standardized_units_per_raw_second=slope[j],
                    logit_mid_minus_low_change_per_second=slope[j]*(beta[1]-beta[0]),
                    logit_high_minus_mid_change_per_second=slope[j]*(beta[2]-beta[1])))
    write(out,'聴取時刻と自動検出の照合.csv',anchors);write(out,'自動検出の活動区間.csv',segments)
    write(out,'時刻を置き換えた際の判定.csv',summary);write(out,'0.01秒刻みの全結果.csv',gridrows)
    write(out,'回答別の確率と重みの変化.csv',response);write(out,'待ち時間1秒当たりのモデル変化.csv',changes)
    assert errors<1e-12 and all(before[p]==sha(p) for p in sources)
    (out/'validation.json').write_text(json.dumps(dict(input_hashes_unchanged=True,baseline_reproduction_error=errors,grid_evaluations=len(gridrows),
        manually_observed='Estimates supplied by the user; interval grid is sensitivity, not repeated recordings.',
        fixed='Only target answer onset changed; original baseline audio value, train-only compensation/scaling, coefficients, remaining four features fixed.',
        limitation='Content onset replacement into a first-VAD-onset model is a sensitivity analysis, not re-training/evaluating commensurate measurement across subjects.'),ensure_ascii=False,indent=2))
    print(f'{len(gridrows)} grid points; original outputs reproduced to {errors:.3g}; source hashes unchanged.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'manual_onset_sensitivity');o=p.parse_args().out.resolve()
    if o==HERE or not o.is_relative_to(HERE):p.error('Use a new output folder under diagnosis/')
    run(o)
