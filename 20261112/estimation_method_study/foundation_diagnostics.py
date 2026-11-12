"""Exact two-modality median-reference decomposition of fixed classifier outputs."""
from foundation_engine import *
from sklearn.metrics import pairwise_distances


def main():
    e=FoundationEngine();s=e.s;rows=[];neighbors=[];start=time.monotonic()
    methods=['legacy_answer_lr','lr_mean','tabpfn35fast_class']
    for scope in ['old20_to_new8','all28_LOPO']:
        for fold,(train,test) in enumerate(e.d.splits(scope)):
            tr=list(train);mean_x=s.matrix(train,'fusion')
            a_x=e.d.matrix(train,'fusion');a_tr=e.d.rows(train)
            answer_clf=classifier().fit(a_x[a_tr],e.s.e.y[a_tr])
            mean_clf=classifier().fit(mean_x[tr],e.y[tr],sample_weight=np.repeat(6.,len(tr)))
            pfn=e.models['tabpfn35fast_class'];pfn.fit(mean_x[tr],e.y[tr])
            for person in test:
                for method in methods:
                    prob={}
                    for coalition,keep in [('none',[]),('text',[0,1]),('audio',[2,3,4]),('both',[0,1,2,3,4])]:
                        xx=np.zeros_like(a_x[e.d.person_rows[person]]) if method=='legacy_answer_lr' else np.zeros_like(mean_x[[person]])
                        original=a_x[e.d.person_rows[person]] if method=='legacy_answer_lr' else mean_x[[person]]
                        xx[:,keep]=original[:,keep]
                        if method=='legacy_answer_lr':pp=aggregate(answer_clf.predict_proba(xx))
                        elif method=='lr_mean':pp=mean_clf.predict_proba(xx)[0]
                        else:
                            pp=np.zeros(3);pp[np.asarray(pfn.classes_,int)]=pfn.predict_proba(xx)[0]
                        prob[coalition]=pp
                    text_phi=.5*(prob['text']-prob['none']+prob['both']-prob['audio'])
                    audio_phi=.5*(prob['audio']-prob['none']+prob['both']-prob['text'])
                    assert np.allclose(prob['none']+text_phi+audio_phi,prob['both'],atol=1e-9)
                    truth=int(e.y[person]);rival=int(np.argmax(prob['both']))
                    rows.append(dict(scope=scope,participant_id=e.d.ids[person],method=method,truth=LABELS[truth],
                        predicted=LABELS[rival],audio_neutral_prediction=LABELS[prob['text'].argmax()],
                        text_neutral_prediction=LABELS[prob['audio'].argmax()],
                        p_true_full=prob['both'][truth],p_true_median=prob['none'][truth],
                        text_shapley_true=text_phi[truth],audio_shapley_true=audio_phi[truth],
                        audio_shapley_low=audio_phi[0],audio_shapley_mid=audio_phi[1],audio_shapley_high=audio_phi[2],
                        audio_neutral_true=prob['text'][truth]))
                for view,take in [('text',[0,1]),('audio',[2,3,4]),('fusion',[0,1,2,3,4])]:
                    dist=pairwise_distances(mean_x[[person]][:,take],mean_x[tr][:,take])[0]
                    ix=np.argsort(dist)[:3]
                    neighbors.append(dict(scope=scope,participant_id=e.d.ids[person],view=view,
                        true_label=LABELS[e.y[person]],neighbor_ids=';'.join(e.d.ids[tr[k]] for k in ix),
                        neighbor_labels=';'.join(LABELS[e.y[tr[k]]] for k in ix),mean_neighbor_distance=float(dist[ix].mean())))
            if (fold+1)%7==0 or scope=='old20_to_new8':print('Foundation explanations',scope,fold+1,'seconds',round(time.monotonic()-start,1),flush=True)
    csv_new('diagnostics/modality_decomposition.csv',rows);csv_new('diagnostics/training_neighbors.csv',neighbors)
    json_new('diagnostics/decomposition_protocol.json',dict(reference='Each model training-median standardized coordinates; absent block set to0',
        grouping=['text two features','audio three features'],four_coalitions=True,
        exact_shapley_sum_checked=True,query_person_excluded=True,
        warning='Model computation explanation only. Synthetic median-reference combinations may be off the real feature manifold; not psychological causal evidence or a deployable neutralization rule.',
        seconds=time.monotonic()-start,network_attempts=e.network_attempts))
    print('Diagnostics completed',len(rows),'cases',flush=True)


if __name__=='__main__':main()
