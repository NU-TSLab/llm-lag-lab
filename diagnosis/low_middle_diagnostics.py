"""Same-question and same-model diagnostics of the low/middle boundary."""
import json, warnings, argparse
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning
from common_audio_rule import Experiment, LABELS, FEATURES, CASES, P, pooled
from run import HERE, ROOT, SOURCE, AUDIT, np, pd, ex, sha, write


def binary(e,tr,te,model):
    d=e.d;tr_rows=d.rows(tr);ix=e.rows(te)
    z=d.features('fusion',tr_rows)
    sl={'text':slice(0,2),'audio':slice(2,5),'fusion':slice(0,5)}[model]
    train=tr_rows[d.coarse[d.who[tr_rows]]<2];y=d.coarse[d.who[train]];counts=np.bincount(y,minlength=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        est=ex.classifier(.1,None).fit(z[train,sl],y,sample_weight=len(y)/(2*counts[y]))
    assert not any(issubclass(w.category,ConvergenceWarning) for w in caught)
    assert np.array_equal(est.classes_,[0,1])
    p=np.c_[est.predict_proba(z[ix,sl]),np.zeros(len(ix))]
    return pooled(p)[0][:,1]


def conditional(p):return p[...,1]/(p[...,0]+p[...,1])


def aggregation_contributions(by):
    rows=[]
    identity=['scope','fold','model_anchor','participant_id','is_control']
    for gkey,g in by.groupby(identity,dropna=False,sort=False):
        assert len(g)==6
        for variant,columns in [('original',P),('short_ratio_rule',[f'corrected_{p}' for p in P])]:
            probabilities=g[columns].to_numpy()
            for r,w in zip(g.to_dict('records'),pooled(probabilities)[1][0]):
                d=r[columns[1]]-r[columns[0]]
                rows.append(dict(**dict(zip(identity,gkey)),method=variant,question=r['question'],p_low=r[columns[0]],p_mid=r[columns[1]],
                                 p_high=r[columns[2]],weight=w,probability_gap_middle_minus_low=d,weighted_gap=w*d))
    return rows


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    path=HERE/'common_audio_rule';files=[path/'被験者別の判定.csv',HERE/'tables/audio_inventory.csv',SOURCE/'input_snapshot.csv',AUDIT/'score_regression/official_scores.csv']
    before={p:sha(p) for p in files};e=Experiment();d=e.d;old=set(map(int,d.old));saved=pd.read_csv(files[0]).set_index(['scope','participant_id','rule'])
    key='brief_nopause_2s_neutral_ratio';results=[];by_q=[];controls=[];matched=[];maxdiff=0.

    def emit(scope,fold,train,test,control=None):
        nonlocal maxdiff
        assert not set(train)&set(test)
        prediction,fixed,affected,answer,data=e.predict(train,test,detail=True)
        if control is None:
            for k in ['fusion_baseline',key]:
                for j,i in enumerate(test):
                    v=prediction[k][j];r=saved.loc[(scope,d.ids[i],k),P].to_numpy(float);maxdiff=max(maxdiff,float(abs(v-r).max()));assert v.argmax()==r.argmax()
            methods={'multiclass_fusion_keep_only_low_mid':conditional(prediction['fusion_baseline']),
                     'multiclass_correct_short_ratio_keep_only_low_mid':conditional(prediction[key])}
            for method in ('text','audio','fusion'):methods['binary_'+method]=binary(e,train,test,method)
            for name,v in methods.items():
                for j,i in enumerate(test):
                    if d.coarse[i]<2:
                        results.append(dict(scope=scope,fold=fold,method=name,participant_id=d.ids[i],true=int(d.coarse[i]),
                             score=d.scores[i],prob_middle=v[j],pred=int(v[j]>.5)))
        for j,i in enumerate(test):
            if control is not None and i==control:
                v=prediction['fusion_baseline'][j]
                controls.append(dict(fold=fold,participant_id=d.ids[i],score=d.scores[i],truth=LABELS[d.coarse[i]],pred=LABELS[v.argmax()],
                                     included_in_training=False,n_train=len(train),correct=bool(v.argmax()==d.coarse[i]),**dict(zip(P,v))))
            relevant=(d.ids[i] in ('P002','P022','P025') or (i==control))
            if not relevant:continue
            for k in ('fusion_baseline',key):
                vv=prediction[k][j];mask=slice(j*6,j*6+6);p=answer[k][mask];po,w=pooled(p)
                assert np.allclose(vv,po[0]);w=w[0];gap=vv[1]-vv[0]
                assert np.isclose(gap,w@(p[:,1]-p[:,0]))
                matched.append(dict(scope=scope,fold=fold,model_anchor=d.ids[control] if control is not None else '',participant_id=d.ids[i],
                    is_control=i==control,score=d.scores[i],paper_label=LABELS[d.coarse[i]],method=k,original_pred=LABELS[prediction['fusion_baseline'][j].argmax()],
                    pred=LABELS[vv.argmax()],middle_minus_low=gap,n_questions_middle_gt_low=int(sum(p[:,1]>p[:,0])),**dict(zip(P,vv))))
            for u,qix in enumerate(data['ix'][j*6:j*6+6],j*6):
                x=data['x'][u];coef=data['coef'][1]-data['coef'][0];con=x*coef;b0=data['bias'][1]-data['bias'][0]
                margin=data['logits'][u,1]-data['logits'][u,0];assert np.isclose(b0+con.sum(),margin)
                q=d.x.question_id.iloc[qix];aid=d.ids[i];corrected=answer[key][u]
                nm=margin-con[4] if affected[key][u] else margin
                assert np.isclose(nm,np.log(corrected[1]/corrected[0]))
                by_q.append(dict(scope=scope,fold=fold,model_anchor=d.ids[control] if control is not None else '',participant_id=aid,
                    is_control=i==control,paper_label=LABELS[d.coarse[i]],paper_score=d.scores[i],question=q,
                    human_oral=CASES.get((aid,q),'未確認'),raw_sentence=d.g['text'][qix,0],raw_vocab=d.g['text'][qix,1],
                    activity_s=data['activity'][u],raw_ratio=data['raw'][u,2],
                    logit_middle_minus_low=margin,logit_gap_after_rule=nm,bias=b0,
                    **{f'std_{name}':v for name,v in zip(FEATURES,x)},**{f'contrib_{name}':v for name,v in zip(FEATURES,con)},
                    p_low=data['pf'][u,0],p_mid=data['pf'][u,1],p_high=data['pf'][u,2],
                    corrected_p_low=corrected[0],corrected_p_mid=corrected[1],corrected_p_high=corrected[2],rule_applied=bool(affected[key][u])))

    for scope,splits in [('lopo',d.splits('all28')),('old20_new8',d.splits('old20_to_new8'))]:
        for f,(train,test) in enumerate(splits,1):emit(scope,f,tuple(map(int,train)),tuple(map(int,test)))
    # The same trained model scores the left-out old anchor and every new middle participant.
    # Do not fit the old anchor, or use a high-scoring old participant in-sample as the control.
    new_middle=tuple(i for i in map(int,d.new) if d.coarse[i]==1);anchor_ids=sorted(i for i in old if d.coarse[i]<2)
    for f,anchor in enumerate(anchor_ids,1):
        emit('matched_old19',f,tuple(sorted(old-{anchor})),(anchor,*new_middle),control=anchor)
    assert maxdiff<1e-12
    s=pd.DataFrame(results);stats=[]
    for keys,g in s.groupby(['scope','method']):
        y,p=g.true,g.pred;mid=y==1;low=y==0
        stats.append(dict(scope=keys[0],method=keys[1],n=len(g),correct=int(y.eq(p).sum()),low_correct=int((low & p.eq(0)).sum()),low_n=int(low.sum()),
            mid_correct=int((mid & p.eq(1)).sum()),mid_n=int(mid.sum()),middle_precision=float((mid & p.eq(1)).sum()/max(1,p.eq(1).sum())),auc=roc_auc_score(y,g.prob_middle)))

    c=pd.DataFrame(controls);by=pd.DataFrame(by_q);match=pd.DataFrame(matched);pair=[]
    for a in c.itertuples():
        if not a.correct:continue
        b=by[by.scope.eq('matched_old19')&by.model_anchor.eq(a.participant_id)]
        u=b[b.is_control].set_index('question')
        for name,g in b[~b.is_control].groupby('participant_id'):
            for z in g.itertuples():
                v=u.loc[z.question];delta=z.logit_middle_minus_low-v.logit_middle_minus_low
                contributions=['bias']+[f'contrib_{k}' for k in FEATURES]
                differences={f'target_minus_control_{h}':getattr(z,h)-v[h] for h in contributions}
                assert np.isclose(sum(differences.values()),delta)
                pair.append(dict(anchor=a.participant_id,anchor_true=a.truth,anchor_score=a.score,target=name,question=z.question,
                                 target_paper_score=z.paper_score,target_human_oral=z.human_oral,
                                 target_original_gap=z.logit_middle_minus_low,anchor_original_gap=v.logit_middle_minus_low,delta_gap=delta,
                                 target_after_p_minus_low=z.corrected_p_mid-z.corrected_p_low,anchor_after_p_minus_low=v.corrected_p_mid-v.corrected_p_low,
                                 target_original_mid=z.p_mid,target_original_low=z.p_low,anchor_original_mid=v.p_mid,anchor_original_low=v.p_low,
                                 target_activity=z.activity_s,anchor_activity=v.activity_s,
                                 same_two_text_inputs=bool(np.allclose([z.raw_sentence,z.raw_vocab],[v.raw_sentence,v.raw_vocab],rtol=0,atol=1e-12)),**differences))
    pp=pd.DataFrame(pair)

    # Exact text-feature collisions: same question, same pair of text measurements, different paper classes.
    feat=pd.DataFrame(d.g['text'],columns=['sentence','vocab']).assign(participant_id=d.x.participant_id,question=d.x.question_id,
        paper_label=LABELS[d.coarse[d.who]])
    f=feat[feat.paper_label.isin(['低','中'])];dups=[]
    for ident, g in f.groupby(['question','sentence','vocab']):
        if g.paper_label.nunique()!=2:continue
        for z in g.itertuples():dups.append(dict(question=z.question,sentence=z.sentence,vocab=z.vocab,participant_id=z.participant_id,paper_label=z.paper_label,
            low_sharing=int(g.paper_label.eq('低').sum()),middle_sharing=int(g.paper_label.eq('中').sum())))
    write(out,'2分類の比較.csv',stats);write(out,'2分類の被験者別結果.csv',s);write(out,'学習外の比較対象.csv',c)
    write(out,'同じモデルでの設問別比較.csv',pp);write(out,'全比較_設問別寄与.csv',by);write(out,'被験者別_低と中の確率差.csv',match)
    write(out,'最終判定の中と低の差_設問別内訳.csv',aggregation_contributions(by))
    write(out,'低と中で同じテキスト特徴だった回答.csv',dups)
    assert all(sha(p)==h for p,h in before.items())
    (out/'validation.json').write_text(json.dumps(dict(reproduction_max_abs_probability_diff=maxdiff,matched_models=len(c),
        all_control_and_target_people_are_outside_training=True,controlled_same_question_comparisons=len(pp),
        group_selection='Matched analysis uses correctly predicted old anchors descriptively; two-class scores include all test low and middle participants. No thresholds selected from outcomes.',
        binary='Same train-fitted preprocessing, fit L2 LR with only low/middle training cases; weight six responses using the original confidence rule. High test cases are excluded from this diagnostic; not a replacement for three-class accuracy.',
        human_ratings_as_predictors=False,text_collision_rows=len(dups),file_hashes_unchanged=True),ensure_ascii=False,indent=2))
    print(f'Reproduced probabilities to {maxdiff:.3g}; {len(c)} paired control models; {len(pp)} same-model/same-question comparisons.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'low_middle_diagnostics');o=p.parse_args().out.resolve()
    if o==HERE or not o.is_relative_to(HERE):p.error('Output must be under diagnosis/')
    run(o)
