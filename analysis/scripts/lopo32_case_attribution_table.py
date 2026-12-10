"""Build the presentation table of feature/answer contributions for fixed-label 32-person LOPO."""
import argparse
import json
from itertools import combinations
from math import factorial
import os
from pathlib import Path

from lopo32_evaluate import CORE, LABEL, OUT, PROB, TEXT, aggregate, labels, save
from lopo32_new_features import sha
from lopo_linear_natural_error_audit import fit
from lopo_score_boundary_search import get_inputs
import numpy as np
import pandas as pd

FEATURES=tuple([*TEXT,*CORE]); IDX=range(len(FEATURES))
NAMES={'sentence_score':'文章難易度','vocabulary_score':'専門語彙難易度',
    'onset':'発声待ち時間','run_mean':'平均連続発話時間','ratio':'内部発話割合'}
MASKS=[frozenset(s) for j in range(6) for s in combinations(IDX,j)]; FULL=frozenset(IDX)


def decompose(clf,x,weights,truth,rival):
    mat=np.concatenate([x*np.array([k in s for k in IDX]) for s in MASKS])
    p=clf.predict_proba(mat).reshape(32,6,3)
    values=dict(zip(MASKS,(p[:,:,truth]-p[:,:,rival])*weights[None,:]))
    phi=np.zeros((6,5))
    for j in IDX:
        for s in MASKS:
            if j in s:continue
            w=factorial(len(s))*factorial(4-len(s))/factorial(5)
            phi[:,j]+=w*(values[s|{j}]-values[s])
    residual=values[FULL]-values[frozenset()]-phi.sum(1)
    np.testing.assert_allclose(residual,np.zeros(6),atol=1e-12,rtol=0)
    return phi,values[frozenset()]


def analyze(source):
    d,s=get_inputs(source);ids=d.participant_id.unique(); y=labels(s,[36.,56.]); modes=['text','audio','early']
    saved=pd.read_csv(source/'participant_probabilities.csv').query('scope=="fixed32" and mode in @modes').set_index(['participant_id','mode'],verify_integrity=True)
    pa=pd.read_csv(source/'answer_probabilities.csv').query('scope=="fixed32" and mode=="early"').set_index(['participant_id','question_id'],verify_integrity=True).sort_index()
    out=[]; detail=[]
    for i,pid in enumerate(ids):
        true=int(y[i]); clf,x,prob,p,w=fit(d,np.arange(32)!=i,i,y)
        r=saved.loc[pid]; pr=int(p.argmax()); t=int(np.flatnonzero(LABEL==r.loc['text','prediction'])[0]); a=int(np.flatnonzero(LABEL==r.loc['audio','prediction'])[0])
        assert set(r.truth)=={LABEL[true]} and LABEL[pr]==r.loc['early','prediction']
        np.testing.assert_allclose(p,r.loc['early',PROB].to_numpy(float),atol=1e-10,rtol=0)
        np.testing.assert_allclose(prob,pa.loc[pid,PROB].to_numpy(float),atol=1e-10,rtol=0)
        np.testing.assert_allclose(w,pa.loc[pid,'weight'].to_numpy(float),atol=1e-10,rtol=0)
        transition='不正解→正解' if t!=true and pr==true else '正解→不正解' if t==true and pr!=true else '両方正解' if t==true else '両方不正解'
        sound_lost=bool(a==true and pr!=true)
        if pr!=true:rival=pr
        elif t!=true:rival=t
        else:rival=int(np.argsort(p)[-2])
        phi,base=decompose(clf,x,w,true,rival); signs=1 if pr==true else -1
        ij=np.unravel_index(np.argmax(signs*phi),phi.shape)
        aq,af=np.unravel_index(np.argmax(signs*phi[:,len(TEXT):]),(6,len(CORE))); af+=len(TEXT)

        def replace(q,k):
            neutral=x.copy(); neutral[q,k]=0.; return w@clf.predict_proba(neutral)

        one=replace(*ij); audio_one=replace(aq,af)
        no_audio=x.copy();no_audio[:,len(TEXT):]=0.;no_audio=w@clf.predict_proba(no_audio)
        equal=prob.mean(0)
        common=dict(participant_id=pid,score=int(s[i]),truth=LABEL[true],text_prediction=LABEL[t],audio_prediction=LABEL[a],
            integrated_prediction=LABEL[pr],text_to_integrated=transition,correct_audio_lost_in_integration=sound_lost,comparison_class=LABEL[rival])
        out.append(dict(**common,**dict(zip(PROB,p)),p_truth=p[true],p_comparison=p[rival],truth_minus_comparison=p[true]-p[rival],
            median_reference_margin=base.sum(),key_question=f'q{ij[0]+1}',key_feature=NAMES[FEATURES[ij[1]]],key_contribution=phi[ij],key_answer_weight=w[ij[0]],
            key_feature_replaced_prediction=LABEL[one.argmax()],key_feature_replaced_margin=one[true]-one[rival],
            key_audio_question=f'q{aq+1}',key_audio_feature=NAMES[FEATURES[af]],key_audio_contribution=phi[aq,af],
            key_audio_replaced_prediction=LABEL[audio_one.argmax()],audio_block_replaced_prediction=LABEL[no_audio.argmax()],
            audio_block_replaced_margin=no_audio[true]-no_audio[rival],equal_weight_prediction=LABEL[equal.argmax()],
            equal_weight_margin=equal[true]-equal[rival]))
        for q in range(6):
            for k,name in enumerate(FEATURES):
                alt=replace(q,k)
                detail.append(dict(**common,question=f'q{q+1}',feature=name,feature_ja=NAMES[name],answer_weight=w[q],
                    answer_prediction=LABEL[prob[q].argmax()],answer_truth_probability=prob[q,true],answer_comparison_probability=prob[q,rival],
                    weighted_shapley=phi[q,k],weighted_feature_reference=base[q],
                    replaced_prediction=LABEL[alt.argmax()],replaced_truth_minus_comparison=alt[true]-alt[rival]))
    frame=pd.DataFrame(out); all_cells=pd.DataFrame(detail)
    assert len(frame)==32 and len(all_cells)==32*6*5
    np.testing.assert_allclose(all_cells.groupby('participant_id').weighted_shapley.sum().to_numpy()+frame.median_reference_margin,
                               frame.truth_minus_comparison,atol=1e-12,rtol=0)
    return frame,all_cells


def display_rows(main):
    z=main[main.text_to_integrated.isin(['不正解→正解','正解→不正解'])|main.correct_audio_lost_in_integration].copy()
    z['group']=np.where(z.text_to_integrated.eq('不正解→正解'),'テキスト→統合で改善',
             np.where(z.text_to_integrated.eq('正解→不正解'),'テキスト→統合で悪化','音声で正解・統合で誤り'))
    z['outcome']=z.text_prediction+' → '+z.integrated_prediction
    z['driver']=z.key_question+' '+z.key_feature
    z['driver_label']=np.where(z.key_contribution.ge(0),z.truth,z.comparison_class)
    z['driver_pp']=z.key_contribution.abs()*100
    return z.sort_values(['group','participant_id'])


def figure(z,dest):
    from lopo32_figures import plot_style
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    plot_style()
    fig,ax=plt.subplots(figsize=(13.2,7.0));ax.set_position([.045,.04,.91,.92]);ax.set_axis_off();ax.set(xlim=(0,1),ylim=(0,1))
    dark='#153c4b'; muted='#476471';line='#dbe5e8'; top=.81; h=.06
    fig.suptitle('音声を組み込むと、誰の判定がどこで動いたか',x=.045,y=.973,ha='left',fontsize=21,fontweight='bold',color=dark)
    ax.text(0,.927,'32名LOPO｜均一4点・境界36／56点｜テキスト単独と特徴量統合を比較',ha='left',fontsize=11,color=muted)
    ax.text(0,.875,'テキスト→統合：8名改善・0名悪化。音声単独では正解したが統合で誤った2名も掲載。',ha='left',fontsize=11,color=dark)
    columns=[('変化',.19),('ID',.077),('正解',.063),('予測\nテキスト→統合',.144),('音声のみ',.083),
             ('最も判定を押した\n設問・特徴',.203),('押した方向',.112),('その値を\n中央値に戻すと',.128)]
    xs=np.r_[0,np.cumsum([w for _,w in columns])]; assert np.isclose(xs[-1],1)
    for j,(k,_) in enumerate(columns):
        ax.add_patch(Rectangle((xs[j],top-h),xs[j+1]-xs[j],h,facecolor='#224d5d',edgecolor='white',linewidth=.7));
        ax.text((xs[j]+xs[j+1])/2,top-h/2,k,ha='center',va='center',fontsize=10,fontweight='bold',color='white')
    for i,row in enumerate(z.itertuples(index=False)):
        bottom=top-(i+2)*h; improved=row.text_to_integrated=='不正解→正解'
        groupfill='#e8f4ee' if improved else '#fff0e8'
        vals=[row.group,row.participant_id,row.truth,row.outcome,row.audio_prediction,row.driver,
              f'{row.driver_label}へ {row.driver_pp:.1f}pt',row.key_feature_replaced_prediction+('（変化）' if row.key_feature_replaced_prediction!=row.integrated_prediction else '')]
        for j,s in enumerate(vals):
            ax.add_patch(Rectangle((xs[j],bottom),xs[j+1]-xs[j],h,facecolor=groupfill if j==0 else '#ffffff' if i%2==0 else '#f7fafb',edgecolor=line,linewidth=.65))
            ax.text((xs[j]+xs[j+1])/2,bottom+h/2,s,ha='center',va='center',fontsize=10 if j!=0 else 9.4,
                    fontweight='bold' if j in (1,6) else 'normal',color=dark)
    ax.text(0,.094,'寄与は、統合モデル内で「正解と対抗クラスの確率差」をどちらに押したか。回答の重みは固定。',fontsize=9.5,color=muted)
    ax.text(0,.047,'「中央値に戻す」は、示した設問のその特徴だけを置き換えた検証。寄与が大きくても、最終ラベルが変わらない場合がある。',fontsize=9.5,color=muted)
    fig.savefig(dest,dpi=180,facecolor='white');plt.close(fig)


def main(source,out):
    paths=[source/f'{k}.csv' for k in ('features_192_answers','paper_item_matrix_anonymous','participant_probabilities','answer_probabilities')]
    source_sha={p:sha(p) for p in paths}
    main,cells=analyze(source); z=display_rows(main)
    totals=main.text_to_integrated.value_counts().to_dict()
    assert totals=={'両方正解':16,'両方不正解':8,'不正解→正解':8} and len(z)==10
    assert all(sha(p)==h for p,h in source_sha.items())
    out.mkdir(parents=True,exist_ok=False); os.environ['MPLCONFIGDIR']=str(out.resolve()/'.matplotlib')
    save(main,out/'all32.csv');save(z,out/'table_cases.csv');save(cells,out/'answer_feature_contributions.csv')
    figure(z,out/'判定変化と設問別特徴量.png')
    (out/'protocol.json').write_text(json.dumps(dict(scope='32-person uniform 4-point fixed 36/56 LOPO; feature-level logistic integration',
        contrast='p(true)-p(rival); rival=text wrong class when fusion corrects it, otherwise wrong fusion class or runner-up',
        source_predictions_reproduced=True,reference='Training-fold median; fixed per-answer weight',
        exact='Fixed-weight per-answer Shapley using all 32 feature subsets; intercept+sum reproduce saved contrast',
        perturbation='Only one input cell replaced by its training median; integration prediction rechecked with fixed weights.',
        caution='Within-model attribution relative to a reference, not a causal decomposition of the difference between text-only and fusion models.',
        transitions=totals),ensure_ascii=False,indent=2))
    print(z[['group','participant_id','truth','outcome','audio_prediction','driver','driver_label','driver_pp','key_feature_replaced_prediction','audio_block_replaced_prediction','equal_weight_prediction']].round(3).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=OUT/'results')
    p.add_argument('--out',type=Path,default=OUT/'fixed32_case_attribution');a=p.parse_args();main(a.source,a.out)
