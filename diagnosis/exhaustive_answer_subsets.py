"""Exhaustively pool the fixed answer-level probabilities over every nonempty subset."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
QS=tuple(f'q{j}' for j in range(1,7))
CL=np.array(['低','中','高'])
COLS=['p_low','p_mid','p_high']
KEYS=['scope','model','participant_id']
MODES=('confidence','uniform')
MASKS={63-sum(1<<j for j in drop):drop for k in range(6) for drop in itertools.combinations(range(6),k)}
assert len(MASKS)==63


def csv(out,n,rows):
    pd.DataFrame(rows).to_csv(out/n,index=False,encoding='utf-8-sig')


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def names(idx):return '+'.join(QS[j] for j in idx) or 'なし'


def decision(pred,base,true):
    if pred==true:return 'still_correct' if base==true else 'rescued'
    if base==true:return 'harmed'
    return 'still_wrong' if pred==base else 'wrong_class_changed'


def score(y,p):
    cm=np.bincount(y*3+p,minlength=9).reshape(3,3);ss=cm.sum(1);pp=cm.sum(0)
    f1=np.divide(2*cm.diagonal(),ss+pp,out=np.zeros(3),where=(ss+pp)>0)
    return dict(n=len(y),n_correct=int(cm.trace()),accuracy=cm.trace()/len(y),macro_f1=f1.mean(),
                middle_n=int(ss[1]),middle_correct=int(cm[1,1]),middle_recall=cm[1,1]/ss[1],cm=cm.tolist())


def run(out):
    src=HERE/'tables/answer_predictions.csv'; prev=HERE/'answer_weight_impact/participant_comparison.csv'
    before={p:sha(p) for p in (src,prev)}
    raw=pd.read_csv(src);old=pd.read_csv(prev).set_index([*KEYS,'aggregation'])
    assert len(raw)==648 and not raw.duplicated([*KEYS,'question_id']).any()
    out.mkdir(parents=True,exist_ok=False)
    individuals=[];person_totals=[];paired=[];validation_diff=0.;n_checks=0
    for key,grp in raw.groupby(KEYS):
        frame=grp.set_index('question_id').loc[list(QS)];assert len(frame)==6 and frame.inherited_subject_label.nunique()==1
        true=int(frame.inherited_subject_label.iloc[0]);p=frame[COLS].to_numpy();ww=frame.weight.to_numpy()
        assert np.allclose(p.sum(1),1) and np.allclose(ww.sum(),1) and (ww>0).all()
        fixed=old.loc[(*key,'confidence')];published=int(np.where(CL==fixed.pred)[0][0]);assert int((ww@p).argmax())==published
        for method in MODES:
            w=ww if method=='confidence' else np.ones(6)
            values={}
            for mask,rm in MASKS.items():
                kept=[j for j in range(6) if mask&(1<<j)];v=np.average(p[kept],axis=0,weights=w[kept])
                win=int(v.argmax());other=np.delete(v,true).max();values[mask]=(v,win,v[true]-other)
                if mask==63 or (method=='confidence' and len(rm)==1):
                    ref=old.loc[(*key,method if not rm else f'drop_{QS[rm[0]]}')]
                    validation_diff=max(validation_diff,float(abs(v-ref[COLS].to_numpy(float)).max()));n_checks+=1
                    assert CL[win]==ref.pred
            bv,bwin,bmargin=values[63];ident=dict(zip(KEYS,key));ident.update(aggregation=method,paper_label=CL[true],paper_index=true,all_six_pred=CL[bwin],all_six_confidence_weighted_pred=CL[published])
            for mask,rm in MASKS.items():
                v,win,margin=values[mask]
                individuals.append(dict(**ident,excluded=names(rm),retained=names(j for j in range(6) if mask&(1<<j)),
                      retained_mask=mask,n_excluded=len(rm),n_retained=6-len(rm),pred=CL[win],pred_index=win,correct=int(win==true),
                      status=decision(win,bwin,true),status_vs_published=decision(win,published,true),changed=int(win!=bwin),
                      p_true=v[true],p_true_change_from_six=v[true]-bv[true],true_margin=margin,true_margin_change_from_six=margin-bmargin,
                      **dict(zip(COLS,v))))
            correct_masks=[mask for mask in MASKS if mask!=63 and values[mask][1]==true]
            min_k=min((len(MASKS[k]) for k in correct_masks),default=None)
            person_totals.append(dict(**ident,six_correct=int(bwin==true),changed_out_of_62=sum(values[k][1]!=bwin for k in correct_masks if k!=63)+sum(values[k][1]!=bwin for k in MASKS if k!=63 and k not in correct_masks),
                 correct_out_of_62=len(correct_masks),rescues_out_of_62=len(correct_masks) if bwin!=true else 0,
                 harms_out_of_62=(62-len(correct_masks)) if bwin==true else 0,
                 min_omissions_for_correct=min_k,min_omission_sets_for_correct=';'.join(names(MASKS[k]) for k in correct_masks if len(MASKS[k])==min_k)))
            # Compare removing q with retaining it, while holding exactly the same other answers fixed.
            for j,q in enumerate(QS):
                deltas=[];p_deltas=[];rescues=harms=changes=0;flag=1<<j
                for keep_other in MASKS:
                    if keep_other&flag:continue
                    without=values[keep_other];with_q=values[keep_other|flag]
                    deltas.append(without[2]-with_q[2]);p_deltas.append(without[0][true]-with_q[0][true]);
                    changes+=int(without[1]!=with_q[1]);rescues+=int(without[1]==true and with_q[1]!=true);harms+=int(without[1]!=true and with_q[1]==true)
                assert len(deltas)==31
                paired.append(dict(**ident,question_id=q,n_same_other_subsets=31,changed=int(changes),rescues=int(rescues),harms=int(harms),
                      mean_delta_true_probability=np.mean(p_deltas),mean_delta_true_margin=np.mean(deltas),
                      min_delta_true_margin=min(deltas),max_delta_true_margin=max(deltas)))
    assert n_checks==864 and validation_diff<1e-12 and len(individuals)==13608
    people=pd.DataFrame(individuals);totals=pd.DataFrame(person_totals)
    common=[]
    for k,g in people.groupby(['scope','model','aggregation','retained_mask'],sort=False):
        status=g.status.value_counts();orig=g.status_vs_published.value_counts();first=g.iloc[0];key=dict(zip(['scope','model','aggregation','retained_mask'],k))
        common.append(dict(**key,excluded=first.excluded,retained=first.retained,n_excluded=first.n_excluded,n_retained=first.n_retained,
                           changed_from_six=int(g.changed.sum()),rescued=int(status.get('rescued',0)),harmed=int(status.get('harmed',0)),
                           rescued_vs_published=int(orig.get('rescued',0)),harmed_vs_published=int(orig.get('harmed',0)),
                           mean_delta_true_probability=g.p_true_change_from_six.mean(),**score(g.paper_index.to_numpy(),g.pred_index.to_numpy())))
    common=pd.DataFrame(common)
    assert len(common)==2*3*2*63
    ranges=[]
    for key,g in common.groupby(['scope','model','aggregation','n_excluded']):
        b=common[(common.scope==key[0])&(common.model==key[1])&(common.aggregation==key[2])&(common.n_excluded==0)].iloc[0];
        hits=g.n_correct;maxhits=hits.max();minhits=hits.min(); best=g[hits==maxhits];worst=g[hits==minhits]
        assert len(g)==[1,6,15,20,15,6][key[3]]
        ranges.append(dict(**dict(zip(['scope','model','aggregation','n_excluded'],key)),n_patterns=len(g),n=int(b.n),baseline_correct=int(b.n_correct),
                     min_correct=int(minhits),max_correct=int(maxhits),average_accuracy=g.accuracy.mean(),
                     best_excluded=';'.join(best.excluded),worst_excluded=';'.join(worst.excluded),
                     n_above_baseline=int((hits>b.n_correct).sum()),n_at_baseline=int((hits==b.n_correct).sum()),n_below_baseline=int((hits<b.n_correct).sum()),
                     min_middle_correct=int(g.middle_correct.min()),max_middle_correct=int(g.middle_correct.max())))
    view=people[people.model.eq('fusion')].copy()
    view=view[['scope','participant_id','paper_label','aggregation','excluded','retained','p_low','p_mid','p_high','pred','correct','status','true_margin_change_from_six']]
    view['scope']=view.scope.map({'lopo':'28名LOPO','old20_new8':'旧20名→追加8名'});view['aggregation']=view.aggregation.map({'confidence':'確信度加重平均','uniform':'均等平均'})
    for c in COLS+['true_margin_change_from_six']:view[c]=(100*view[c]).round(3)
    view.columns=['評価','被験者','正解','集約方法','外す設問','残す設問','低(%)','中(%)','高(%)','最終判定','正解(1/0)','6問からの変化','正解と最有力誤答クラスの確率差の変化(pt)']
    csv(out,'統合モデル_被験者別_全組合せ.csv',view)
    csv(out,'participant_all_models.csv',people)
    csv(out,'共通セット_全体成績.csv',common)
    csv(out,'除外数別_最低最高.csv',ranges)
    csv(out,'被験者別_正解可能な組合せ.csv',totals)
    csv(out,'設問別_同じ残り回答での影響.csv',paired)
    csv(out,'共通セット_1問だけ除外.csv',common[common.n_excluded<=1])
    assert all(sha(p)==before[p] for p in before)
    validation=dict(scopes={'lopo':28,'old20_new8':8},n_exclusion_patterns=62,n_subsets_including_baseline=63,
                 pattern_counts=[1,6,15,20,15,6],n_active_models=3,aggregation_methods=list(MODES),
                 n_person_subset_predictions=len(individuals),original_reproduction_checks=n_checks,
                 max_probability_error_vs_prior=validation_diff,trained_models=0,file_hashes_unchanged=True,
                 note='Saved probability outputs were held fixed. Global and individualized best results were selected after examining the data and are diagnostic only.')
    (out/'validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2))
    print(json.dumps(validation,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE/'answer_subset_exhaustive');out=ap.parse_args().out.resolve()
    if out==HERE or not out.is_relative_to(HERE):ap.error('Output must be under diagnosis/')
    run(out)
