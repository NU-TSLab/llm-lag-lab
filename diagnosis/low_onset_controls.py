"""Compare listened low controls with the prior middle onset checks, without imputing nonanswers."""
import argparse
import json
from itertools import combinations, product
from pathlib import Path
from scipy.special import softmax
from sklearn.preprocessing import RobustScaler
from common_audio_rule import Experiment, LABELS, P, pooled
from manual_onset_sensitivity import spans_from_frozen_vad
from run import HERE, SOURCE, np, pd, sha, write

OBS={'P006':{'q2':((.9,1.1),(4.3,4.7),'フィラー'), 'q6':((.8,1.0),(16.1,16.4),'独り言で考えを整理')},
     'P019':{'q2':((4.7,5),(7.4,7.6),'えっと'), 'q6':((.8,1.1),None,'わからないのみ')},
     'P018':{'q2':((3.7,4),None,'わからないのみ'), 'q6':((1.2,1.5),None,'わからないのみ')}}


def run(out):
    e=Experiment();d=e.d;out.mkdir(parents=True,exist_ok=False)
    prior=HERE/'tables/participant_predictions.csv';old19_file=HERE/'low_middle_diagnostics/学習外の比較対象.csv'
    midfile=HERE/'onset_control_comparison/聴取と自動検出の比較.csv'
    source=[prior,old19_file,midfile,SOURCE/'energy_cache.npz',SOURCE/'recording_map.csv']
    hashes={k:sha(k) for k in source};old=pd.read_csv(prior);old=old[(old.model=='fusion')&old.scope.isin(['lopo','old20_new8'])].set_index(['scope','participant_id'],verify_integrity=True)
    old19=pd.read_csv(old19_file).set_index('participant_id',verify_integrity=True)
    note=[];results=[];qeffects=[];maxdiff=0.
    for pid,group in OBS.items():
        i=d.ids.index(pid);assert d.coarse[i]==0
        for q,(voice,content,label) in group.items():
            n=d.person_rows[i][int(q[1:])-1];k=d.map.answer.iloc[n];r=d.raw[n,0];s=spans_from_frozen_vad(d,k);assert np.isclose(s[0][0],r)
            note.append(dict(participant_id=pid,question=q,paper_label='低',paper_score=d.scores[i],event=label,
                         detector_first=r,human_first_lo=voice[0],human_first_hi=voice[1],human_content_lo=content[0] if content else np.nan,
                         human_content_hi=content[1] if content else np.nan,content_exists=bool(content),
                         content_minus_auto_lo=content[0]-r if content else np.nan,content_minus_auto_hi=content[1]-r if content else np.nan,
                         content_minus_first_lo=content[0]-voice[1] if content else np.nan,content_minus_first_hi=content[1]-voice[0] if content else np.nan,
                         detected_segments_through_content=';'.join(f'{a:.2f}-{b:.2f}' for a,b in s if a<=(content or voice)[1]+1)))
        folds=[('lopo',tuple(j for j in range(28) if j!=i))];old_indices=tuple(map(int,d.old))
        if i in old_indices:folds.append(('old19',tuple(j for j in old_indices if j!=i)))
        else:folds.append(('old20_new8',old_indices))
        for scope,train in folds:
            assert i not in train
            _,_,_,_,res=e.predict(train,(i,),detail=True);base=res['pf'];v0,w0=pooled(base);w0=w0[0];v0=v0[0]
            rr=old19.loc[pid] if scope=='old19' else old.loc[(scope,pid)]
            maxdiff=max(maxdiff,float(abs(v0-rr[P].to_numpy(float)).max()));assert v0.argmax()==0
            tr=d.rows(train);ix=d.person_rows[i]
            floor=max(.1*np.median(abs(d.reference[tr,0])),.001)
            z=(d.raw[:,0]-d.reference[:,0])/(abs(d.reference[:,0])+floor)
            centers=np.array([np.median(z[tr[d.slots[tr]==k]]) for k in range(6)]);z=z-centers[d.slots]
            sc=RobustScaler().fit(z[tr,None]);assert np.allclose(sc.transform(z[ix,None]).ravel(),res['x'][:,2],atol=1e-12,rtol=0)
            factor=1/((abs(d.reference[ix,0])+floor)*sc.scale_[0]);r0=d.raw[ix,0]

            def simulate(replacement):
                x=r0.copy()
                for q,t in replacement.items():x[int(q[1:])-1]=t
                pp=softmax(res['logits']+((x-r0)*factor)[:,None]*res['coef'][:,2],axis=1)
                z,w=pooled(pp);return z[0],w0@pp,pp,w[0]

            cases=[('auto',{})]
            for m,k in [('first_voice',0),('content_where_available',1)]:
                allowed={q:v[k] for q,v in group.items() if v[k] is not None}
                for n in range(1,len(allowed)+1):
                    for subset in combinations(allowed,n):cases.append((m,{q:allowed[q] for q in subset}))
            for m,qs in cases:
                p,fix,pp,w=simulate({q:sum(span)/2 for q,span in qs.items()})
                ident=dict(participant_id=pid,scope=scope,mode=m,replaced=';'.join(qs) or 'なし',n_train=len(train),
                           known_nonanswers=';'.join(q for q,t in group.items() if t[1] is None))
                choices=[np.arange(round(100*a),round(100*b)+1)/100 for a,b in qs.values()]
                sims=[simulate(dict(zip(qs,k)))[:2] for k in product(*choices)]
                vv=np.array(sims);pred=vv[:,0].argmax(1);fpred=vv[:,1].argmax(1)
                results.append(dict(**ident,pred=LABELS[p.argmax()],fixed_weights_pred=LABELS[fix.argmax()],
                    p_mid_delta=p[1]-v0[1],mid_min=float(vv[:,0,1].min()),mid_max=float(vv[:,0,1].max()),
                    n_grid=len(vv),n_low=int((pred==0).sum()),n_mid=int((pred==1).sum()),n_high=int((pred==2).sum()),
                    n_low_fixed_weights=int((fpred==0).sum()),**dict(zip(P,p))))
                for q in qs:
                    k=int(q[1:])-1
                    qeffects.append(dict(**ident,question=q,used_s=sum(qs[q])/2,orig_s=r0[k],
                        orig_p_low=base[k,0],new_p_low=pp[k,0],orig_p_mid=base[k,1],new_p_mid=pp[k,1],
                        orig_p_high=base[k,2],new_p_high=pp[k,2],orig_weight=w0[k],new_weight=w[k]))
    a=pd.DataFrame(note);middle=pd.read_csv(midfile)
    assert len(a)==6 and sum(a.content_exists)==3 and maxdiff<1e-12 and all(sha(k)==v for k,v in hashes.items())
    write(out,'低の聴取と自動検出の照合.csv',a);write(out,'低の判定に及ぼした影響.csv',results);write(out,'低の回答別の変化.csv',qeffects)
    write(out,'低と中の説明開始差の比較.csv',pd.concat([a[['participant_id','question','paper_label','content_minus_first_lo','content_minus_first_hi']],
          middle.rename(columns={'human_content_after_human_first_lo':'content_minus_first_lo','human_content_after_human_first_hi':'content_minus_first_hi'})
          .assign(paper_label='中')[['participant_id','question','paper_label','content_minus_first_lo','content_minus_first_hi']]],ignore_index=True))
    (out/'validation.json').write_text(json.dumps(dict(reproduction_max_diff=maxdiff,reported_low_answer_files=len(a),low_files_with_substantive_onset=int(a.content_exists.sum()),
        low_noanswer_content_onset_assigned=False,noanswer_handling='Leave original onset untouched when testing content replacement; first-voice replacement is a separate sensitivity condition.',
        fitted_training_pipeline_fixed=True,data_hashes_unchanged=True),ensure_ascii=False,indent=2))
    print(f'{len(a)} low recordings; {len(results)} comparisons; original baseline reproduced to {maxdiff:.3g}')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'low_onset_controls');o=p.parse_args().out.resolve()
    if o==HERE or not o.is_relative_to(HERE):p.error('Output needs an unused directory under diagnosis/')
    run(o)
