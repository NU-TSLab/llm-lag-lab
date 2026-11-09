"""Paired, participant-block uncertainty for matched held-out predictions. No fitting here."""
from common import *

PAIRS=[
 ('main','question_text','question_fusion'),
 ('main','question_text','question_fusion_activity'),
 ('main','question_text','question_fusion_temporal5'),
 ('text_length','q_text_length','q_text_length_audio'),
 ('text_length','q_text_length','q_text_length_audio_activity'),
 ('text_length','q_text_length_noanswer','q_text_length_noanswer_audio_activity'),
 ('text_control','q_tfidf','q_tfidf_audio'),
 ('ordinal','question_text','question_fusion'),
 ('ordinal','question_text','question_fusion_temporal5'),
]

def macro_from_cm(cm):
    tp=np.diagonal(cm,axis1=-2,axis2=-1);den=cm.sum(-2)+cm.sum(-1)
    return np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den>0).mean(-1)

def run_pair(frame,left,right,scope,stage,origin,rng):
    keys=['participant_id','question_id'];cols=keys+['cohort','truth','predicted','p_low','p_mid','p_high']
    x=frame[(frame.scope==scope)&(frame.stage==stage)]
    a=x[x.family==left][cols];b=x[x.family==right][cols]
    z=a.merge(b,on=keys,suffixes=('_text','_audio'),validate='one_to_one')
    if len(z)==0:return None,[],[]
    assert (z.truth_text==z.truth_audio).all() and (z.cohort_text==z.cohort_audio).all()
    t=z.truth_text.to_numpy();pa=z.predicted_text.to_numpy();pb=z.predicted_audio.to_numpy()
    ca=pa==t;cb=pb==t;ids=sorted(z.participant_id.unique());deltas=[];cms=[]
    for p in ids:
        ii=z.participant_id.to_numpy()==p;deltas.append(np.mean(cb[ii].astype(float)-ca[ii].astype(float)))
        cms.append(np.stack([confusion_matrix(t[ii],pred[ii],labels=LABELS) for pred in [pa,pb]]))
    cms=np.asarray(cms);deltas=np.asarray(deltas);n=len(ids)
    # Resample participant profiles; preserve old/new group sizes when both are present.
    idcohort=z.groupby('participant_id').cohort_text.first().reindex(ids).to_numpy();weights=np.zeros((20000,n),int)
    for cohort in sorted(set(idcohort)):
        ix=np.flatnonzero(idcohort==cohort);weights[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=20000)
    boot_cm=np.einsum('bi,imjk->bmjk',weights,cms);acc=np.trace(boot_cm,axis1=-2,axis2=-1)/boot_cm.sum((-1,-2))
    da=acc[:,1]-acc[:,0];df=macro_from_cm(boot_cm)[:,1]-macro_from_cm(boot_cm)[:,0]
    if n<=16:
        signs=np.array(list(itertools.product([-1,1],repeat=n)));null=signs@deltas/n
        p=float(np.mean(abs(null)>=abs(deltas.mean())-1e-12));perms=len(null)
    else:
        signs=rng.choice([-1,1],size=(99999,n));null=signs@deltas/n
        p=float((1+np.sum(abs(null)>=abs(deltas.mean())-1e-12))/(len(null)+1));perms=len(null)
    row=dict(origin=origin,scope=scope,stage=stage,left=left,right=right,n_people=n,n_answers=len(z),
      correct_left=int(ca.sum()),correct_right=int(cb.sum()),rescued=int((~ca&cb).sum()),harmed=int((ca&~cb).sum()),
      both_correct=int((ca&cb).sum()),both_wrong=int((~ca&~cb).sum()),accuracy_difference=float(cb.mean()-ca.mean()),
      accuracy_ci_low=float(np.quantile(da,.025)),accuracy_ci_high=float(np.quantile(da,.975)),
      f1_difference=float(f1_score(t,pb,labels=LABELS,average='macro',zero_division=0)-f1_score(t,pa,labels=LABELS,average='macro',zero_division=0)),
      f1_ci_low=float(np.quantile(df,.025)),f1_ci_high=float(np.quantile(df,.975)),block_signflip_p=p,signflip_count=perms)
    z['outcome']=np.select([ca&cb,~ca&cb,ca&~cb],['both_correct','rescued','harmed'],default='both_wrong')
    for k,v in dict(origin=origin,scope=scope,stage=stage,left=left,right=right).items():z[k]=v
    perquestion=[]
    for question,part in z.groupby('question_id'):
        perquestion.append(dict(origin=origin,scope=scope,stage=stage,left=left,right=right,question_id=question,
          n=len(part),**{k:int((part.outcome==k).sum()) for k in ['both_correct','rescued','harmed','both_wrong']}))
    return row,z.to_dict('records'),perquestion

def main():
    files={'main':'main/answer_predictions.csv','text_length':'text_length/predictions.csv','text_control':'text_control/predictions.csv','ordinal':'ordinal/predictions.csv'}
    dfs={k:pd.read_csv(OUT/v) for k,v in files.items()}
    print({k:sorted(v.family.unique()) for k,v in dfs.items()},flush=True)
    rng=np.random.default_rng(2026110903);results=[];cases=[];questions=[]
    for origin,left,right in PAIRS:
        frame=dfs[origin]
        assert left in set(frame.family) and right in set(frame.family),(origin,left,right)
        for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
            for stage in ['fixed','nested']:
                row,cc,qq=run_pair(frame,left,right,scope,stage,origin,rng)
                if row is not None:results.append(row);cases+=cc;questions+=qq
        print('paired bootstrap complete',origin,left,right,flush=True)
    csv_new('paired/comparisons.csv',results);csv_new('paired/cases.csv',cases);csv_new('paired/by_question.csv',questions)
    md_new('paired/注意事項.md','参加者単位20,000回ブートストラップ。旧20・追加8の両群を含む場合は群別人数を保持した。固定済み予測に対する条件付き不確実性であり、再学習や過去の特徴探索を反復した区間ではない。符号反転検定は参加者単位の精度差を用いる。多くの比較を行った探索結果であり、未補正p値を確証的な有意差と呼ばない。追加8名は既に繰り返し参照済みで独立した最終評価ではない。')
if __name__=='__main__':main()
