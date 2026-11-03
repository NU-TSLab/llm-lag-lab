"""Literal fixed train/validation/test split; do not refit on validation."""
import run as r
from sklearn.model_selection import train_test_split
def main():
    for vad in ['base','winner']:r.DATA[vad]=r.pd.read_csv(r.OUT/(vad+'_features.csv'))
    r.META=r.DATA['base'].drop_duplicates('participant_id').set_index('participant_id').sort_index()
    old=r.META.index[r.META.cohort=='old20'].tolist();new=r.META.index[r.META.cohort=='new8'].tolist()
    tr,va=train_test_split(old,test_size=6,random_state=42,stratify=r.truth(old))
    assert not(set(tr)&set(va) or set(tr)&set(new) or set(va)&set(new))
    rows=[]
    for i,cfg in enumerate(r.CONFIGS):
        yp,_=r.fit_predict(tr,va,cfg)
        rows.append(dict(index=i,config=r.json.dumps(cfg),validation_accuracy=r.accuracy_score(r.truth(va),yp),validation_f1=r.f1_score(r.truth(va),yp,labels=r.LABELS,average='macro',zero_division=0)))
    best=max(rows,key=lambda d:(d['validation_accuracy'],d['validation_f1'],-d['index']))
    cfg=r.CONFIGS[best['index']];yp,_=r.fit_predict(tr,new,cfg)
    r.pd.DataFrame(rows).to_csv(r.OUT/'three_way_candidates.csv',index=False)
    r.pd.DataFrame(dict(participant_id=new,truth=r.truth(new),predicted=yp)).to_csv(r.OUT/'three_way_predictions.csv',index=False)
    meta=dict(train=sorted(tr),validation=sorted(va),test=sorted(new),seed=42,config=cfg,validation_accuracy=best['validation_accuracy'],test_correct=int((r.truth(new)==yp).sum()),test_accuracy=r.accuracy_score(r.truth(new),yp),cm=r.confusion_matrix(r.truth(new),yp,labels=r.LABELS).tolist(),refit_on_validation=False)
    (r.OUT/'three_way_result.json').write_text(r.json.dumps(meta,ensure_ascii=False,indent=2))
    print(r.json.dumps(meta,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
