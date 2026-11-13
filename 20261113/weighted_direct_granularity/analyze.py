"""Summarize DIRECT K-class metrics, keeping different target definitions separate."""
from validate import *

NAMES={3:['低','中','高'],4:['低','中低','中高','高'],5:['低1','低2','中低','中高','高']}


def stats(cm):
    diag=np.diagonal(cm,axis1=-2,axis2=-1);supp=cm.sum(-1);pc=cm.sum(-2)
    r=np.divide(diag,supp,out=np.zeros_like(diag,dtype=float),where=supp>0);p=np.divide(diag,pc,out=np.zeros_like(diag,dtype=float),where=pc>0)
    f1=np.divide(2*r*p,r+p,out=np.zeros_like(r),where=r+p>0);n=cm.sum((-2,-1))
    ba=np.divide(r.sum(-1),(supp>0).sum(-1),out=np.zeros_like(n,dtype=float),where=(supp>0).sum(-1)>0)
    return dict(n=n,correct=diag.sum(-1),accuracy=diag.sum(-1)/n,macro_f1=f1.mean(-1),recall=r,balanced_accuracy=ba)


def main():
    rows=[];perperson=[];lopo=[];perclass=[];trialrows=[];changes=[];supportrows=[]
    for scope in ['LOPO28','holdout22_6']:
        archive=np.load(OUT/f'{scope}_direct_predictions.npz');z={name:archive[name] for name in archive.files}
        ids=list(z['person_ids']);te=z['test_people'];prob=z['probabilities'];pred=prob.argmax(-1)
        for s,scheme in enumerate(SCHEMES):
            for ki,k in enumerate([3,4,5]):
                y=z['truth'][:,s,ki];cm=np.zeros((len(y),5,k,k),int)
                for a0 in range(k):
                    for b0 in range(k):cm[:,:,a0,b0]=((y[:,None,:]==a0)&(pred[:,s,ki]==b0)).sum(-1)
                st=stats(cm);total=cm.sum(0);tt=stats(total)
                maj=z['majority_prediction'][:,s,ki];majacc=float((y==maj[:,None]).mean())
                missing=z['training_support'][:,s,ki,:k]==0
                supportrows.append(dict(scope=scope,scheme=scheme,k=k,folds=len(y),
                    folds_with_missing_training_class=int(missing.any(1).sum()),
                    test_events_unseen_training_class=int(z['test_unseen_training_class'][:,s,ki].sum()),
                    per_class_missing_folds=json.dumps(missing.sum(0).tolist())))
                for f,model in enumerate(MODELS):
                    rows.append(dict(scope=scope,scheme=scheme,k=k,model=model,folds=len(y),n_people=28,repeated_test_events=int(tt['n'][f]),
                        correct=int(tt['correct'][f]),accuracy=float(tt['accuracy'][f]),macro_f1=float(tt['macro_f1'][f]),
                        balanced_accuracy=float(tt['balanced_accuracy'][f]),per_class_recall=json.dumps(tt['recall'][f].tolist()),
                        cm=json.dumps(total[f].tolist()),truth_counts=json.dumps(total[f].sum(1).tolist()),majority_accuracy=majacc,
                        split_accuracy_p025=float(np.quantile(st['accuracy'][:,f],.025)),split_accuracy_p975=float(np.quantile(st['accuracy'][:,f],.975)),
                        mean_split_macro_f1=float(st['macro_f1'][:,f].mean()),perfect_splits=int((st['accuracy'][:,f]==1).sum())))
                    for j in range(k):perclass.append(dict(scope=scope,scheme=scheme,k=k,model=model,label=NAMES[k][j],
                        n_events=int(total[f,j].sum()),correct_events=int(total[f,j,j]),recall=float(tt['recall'][f,j])))
                    for i,pid in enumerate(ids):
                        rr,cc=np.where(te==i);yy=y[rr,cc];yp=pred[rr,s,ki,f,cc]
                        perperson.append(dict(scope=scope,scheme=scheme,k=k,model=model,participant_id=pid,evaluations=len(rr),accuracy=float((yy==yp).mean()),
                            true_label_distribution=json.dumps(np.bincount(yy,minlength=k).tolist()),predicted_label_distribution=json.dumps(np.bincount(yp,minlength=k).tolist())))
                    if scope=='LOPO28':
                        for b in range(28):
                            yy=int(y[b,0]);yp=int(pred[b,s,ki,f,0]);q=prob[b,s,ki,f,0,:k]
                            lopo.append(dict(scheme=scheme,k=k,model=model,participant_id=ids[te[b,0]],truth=NAMES[k][yy],predicted=NAMES[k][yp],
                                correct=bool(yy==yp),probabilities=json.dumps(q.tolist())))
                    else:
                        for b in range(len(y)):trialrows.append(dict(trial=b+1,scheme=scheme,k=k,model=model,correct=int(st['correct'][b,f]),accuracy=st['accuracy'][b,f]))
                    if ki:
                        ca=pred[:,s,0,f]==z['truth'][:,s,0];cb=pred[:,s,ki,f]==y
                        changes.append(dict(scope=scope,scheme=scheme,k=k,model=model,
                            three_correct_fine_wrong=int((ca&~cb).sum()),three_wrong_fine_correct=int((~ca&cb).sum()),
                            both_correct=int((ca&cb).sum()),both_wrong=int((~ca&~cb).sum()),
                            warning='Correctness uses each task own labels; fine wrong may still be right in its parent class. Not same-task accuracy gains.'))
    csvnew('metrics.csv',rows);csvnew('per_class_metrics.csv',perclass);csvnew('participant_metrics.csv',perperson)
    csvnew('LOPO28_predictions.csv',lopo);csvnew('holdout_trial_metrics.csv',trialrows);csvnew('correctness_changes_different_tasks.csv',changes);csvnew('missing_training_classes.csv',supportrows)
    # A convenient separate label workbook; no replacement of the source scoring table.
    import openpyxl
    wb=openpyxl.Workbook();ws=wb.active;ws.title='再採点3・4・5分類';ws.append(['匿名ID','参加者ID','再採点得点','3分類','4分類','5分類'])
    label=pd.read_csv(OUT/'再採点得点_3_4_5分類ラベル.csv')
    for r in label.itertuples(index=False,name=None):ws.append([r[0],r[1],r[2],NAMES[3][r[3]],NAMES[4][r[4]],NAMES[5][r[5]]])
    note=wb.create_sheet('境界');note.append(['分類数','得点の境界','注意'])
    for k in EDGES:note.append([k,'・'.join(str(int(x)) for x in EDGES[k]),'境界は上側に含む。表示丸め前の得点で分類。'])
    for sheet in wb:
        sheet.freeze_panes='A2'
        for column in sheet.columns:sheet.column_dimensions[column[0].column_letter].width=24
    for row in ws.iter_rows(min_row=2):row[2].number_format='0.00'
    wb.save(exclusive('再採点_4分類5分類_ラベル一覧.xlsx'))
    print(pd.DataFrame(rows).query("scheme=='weighted_all28'")[['scope','model','k','accuracy','macro_f1','majority_accuracy']].to_string(index=False),flush=True)


if __name__=='__main__':main()
