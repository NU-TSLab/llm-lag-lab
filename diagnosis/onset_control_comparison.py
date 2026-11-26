"""Replay onset changes for listened controls and errors using speaker-disjoint models."""
import argparse
import json
from itertools import combinations, product
from pathlib import Path
from scipy.special import softmax
from sklearn.preprocessing import RobustScaler
from common_audio_rule import Experiment, LABELS, pooled, P
from manual_onset_sensitivity import RANGES, spans_from_frozen_vad
from run import HERE, SOURCE, np, pd, sha, write

OBS={**RANGES,'P004':{'q2':{'first_voice':(3.9,4.2),'content':(10.8,11.1)},
                     'q6':{'first_voice':(6.8,7.0),'content':(11.8,12.1)}},
              'P011':{'q2':{'first_voice':(.50,.50),'content':(.80,.80)},
                      'q6':{'first_voice':(3.2,3.5),'content':(3.2,3.5)}}}
CONTROLS=['P004','P011']


def run(out):
    e=Experiment();d=e.d;out.mkdir(parents=True,exist_ok=False)
    existing=HERE/'tables/participant_predictions.csv';prior=HERE/'low_middle_diagnostics/被験者別_低と中の確率差.csv'
    protected={p:sha(p) for p in (existing,prior,SOURCE/'recording_map.csv',SOURCE/'energy_cache.npz')}
    old=pd.read_csv(existing);old=old[(old.model=='fusion')&old.scope.isin(['lopo','old20_new8'])].set_index(['scope','participant_id'],verify_integrity=True)
    archived=pd.read_csv(prior);archived=archived[(archived.scope=='matched_old19')&(archived.method=='fusion_baseline')].set_index(['model_anchor','participant_id'],verify_integrity=True)
    annotation=[];vad=[];rows=[];max_err=0.
    for pid,qvals in OBS.items():
        i=d.ids.index(pid)
        for q,obs in qvals.items():
            row=d.person_rows[i][int(q[1:])-1];start=float(d.raw[row,0]);rv=d.map.answer.iloc[row];first=obs['first_voice'];content=obs['content']
            seg=spans_from_frozen_vad(d,rv);assert np.isclose(start,seg[0][0])
            annotation.append(dict(participant_id=pid,question=q,detected_s=start,
                human_first_lo=first[0],human_first_hi=first[1],human_content_lo=content[0],human_content_hi=content[1],
                after_detector_lo=content[0]-start,after_detector_hi=content[1]-start,
                human_content_after_human_first_lo=0 if first==content else content[0]-first[1],
                human_content_after_human_first_hi=0 if first==content else content[1]-first[0],
                first_detected_segment_ends=seg[0][1]))
            vad.extend(dict(participant_id=pid,question=q,start_s=s,end_s=t) for s,t in seg if s<=content[1]+1)

    jobs=[('lopo','',pid,tuple(j for j in range(28) if d.ids[j]!=pid)) for pid in OBS]
    jobs.append(('old20_new8','','P025',tuple(map(int,d.old))))
    for anchor in CONTROLS:
        train=tuple(int(j) for j in d.old if d.ids[j]!=anchor)
        jobs.extend([('matched_old19',anchor,pid,train) for pid in (anchor,'P025')])
    for scope,anchor,pid,train in jobs:
        i=d.ids.index(pid);assert i not in train;g=OBS[pid];tr=d.rows(train);ix=d.person_rows[i]
        _,_,_,_,res=e.predict(train,(i,),detail=True);base=res['pf'];p0,w0=pooled(base);p0=p0[0];w0=w0[0]
        ref=archived.loc[(anchor,pid)] if anchor else old.loc[(scope,pid)]
        max_err=max(max_err,float(abs(p0-ref[P].to_numpy(float)).max()))
        floor=max(.1*np.median(abs(d.reference[tr,0])),.001)
        a=(d.raw[:,0]-d.reference[:,0])/(abs(d.reference[:,0])+floor)
        q_median=np.array([np.median(a[tr[d.slots[tr]==q]]) for q in range(6)]);a-=q_median[d.slots]
        scaler=RobustScaler().fit(a[tr,None]);assert np.allclose(scaler.transform(a[ix,None]).ravel(),res['x'][:,2],atol=1e-12,rtol=0)
        factor=1/((abs(d.reference[ix,0])+floor)*scaler.scale_[0]);onset=d.raw[ix,0];logits=res['logits'];slopes=res['coef'][:,2]

        def aggregate(replacement):
            x=onset.copy()
            for q,s in replacement.items():x[int(q[1:])-1]=s
            new=softmax(logits+((x-onset)*factor)[:,None]*slopes,axis=1)
            pp,_=pooled(new)
            return pp[0],w0@new

        work=[('auto',())]+[(kind,sub) for kind in ('first_voice','content') for n in range(1,len(g)+1) for sub in combinations(g,n)]
        for kind,sub in work:
            seq=[np.arange(round(g[q][kind][0]*100),round(g[q][kind][1]*100)+1)/100 for q in sub]
            mat=np.array([aggregate(dict(zip(sub,grid))) for grid in product(*seq)])
            pred=mat[:,0].argmax(1);fixed=mat[:,1].argmax(1);center=aggregate({q:sum(g[q][kind])/2 for q in sub})[0]
            rows.append(dict(scope=scope,model_anchor=anchor,participant_id=pid,score=d.scores[i],type=kind,
                             replaced=';'.join(sub) or 'なし',n_train=len(train),n_grid=len(pred),truth='中',
                             original_pred=LABELS[p0.argmax()],pred_at_center=LABELS[center.argmax()],
                             n_low=int(sum(pred==0)),n_mid=int(sum(pred==1)),n_high=int(sum(pred==2)),
                             n_mid_with_old_weights=int(sum(fixed==1)),min_mid=float(mat[:,0,1].min()),max_mid=float(mat[:,0,1].max()),
                             mid_minus_low_center=center[1]-center[0],mid_minus_high_center=center[1]-center[2],**dict(zip(P,center))))
    assert max_err<1e-12 and all(sha(p)==h for p,h in protected.items())
    write(out,'聴取と自動検出の比較.csv',annotation);write(out,'検出した区間.csv',vad);write(out,'比較対象を含む置換結果.csv',rows)
    (out/'validation.json').write_text(json.dumps(dict(source_hashes_unchanged=True,n_intervals=len(annotation),n_models=len({(scope,anchor,train) for scope,anchor,_,train in jobs}),
        n_subject_model_pairs=len(jobs),n_grid=int(sum(r['n_grid'] for r in rows)),reproduction_error=max_err,
        interpretation='Only onset for manually reviewed responses is changed. Training, baseline values, and remaining features frozen. Speaker-disjoint. Grid is sensitivity, not new independent recordings.'),ensure_ascii=False,indent=2))
    print('checked',len(annotation),'listened recordings and',len(jobs),'subject/model pairs; baseline max discrepancy',max_err,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'onset_control_comparison');path=p.parse_args().out.resolve()
    if path==HERE or not path.is_relative_to(HERE):p.error('Use a new directory under diagnosis/')
    run(path)
