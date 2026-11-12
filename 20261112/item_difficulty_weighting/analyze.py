"""Summaries for user's final ratio-only clarification and unchanged audio3 inputs."""
from run import *


def multicm(y,p):
    # y: folds,tests; p: folds,models,tests
    cm=np.zeros((len(y),p.shape[1],3,3),int)
    for i in range(3):
        for j in range(3):cm[:,:,i,j]=((y[:,None,:]==i)&(p==j)).sum(-1)
    return cm


def cmstats(cm):
    n=cm.sum((-2,-1));diag=np.diagonal(cm,axis1=-2,axis2=-1);support=cm.sum(-1);predcount=cm.sum(-2)
    rec=np.divide(diag,support,out=np.zeros_like(diag,dtype=float),where=support>0)
    pre=np.divide(diag,predcount,out=np.zeros_like(diag,dtype=float),where=predcount>0)
    f1=np.divide(2*rec*pre,rec+pre,out=np.zeros_like(rec),where=rec+pre>0)
    ba=np.divide(rec.sum(-1),(support>0).sum(-1),out=np.zeros_like(n,dtype=float),where=(support>0).sum(-1)>0)
    return dict(n=n,correct=diag.sum(-1),accuracy=diag.sum(-1)/n,macro_f1=f1.mean(-1),balanced_accuracy=ba,recall=rec)


def main():
    people=pd.read_csv(HERE/'再採点_全28名.csv');metricsrows=[];participantrows=[];loporows=[];splitrows=[];pairs=[];targetrows=[]
    for scope in ['LOPO28','holdout22_6']:
        archive=np.load(HERE/f'{scope}_predictions_ratio_final.npz')
        z={key:archive[key] for key in archive.files}  # Decompress each array once.
        p=z['probabilities'];pred=p.argmax(-1);y=z['truth'];test=z['test_people'];ids=list(z['person_ids'])
        for s,scheme in enumerate(SCHEMES):
            cm=multicm(y[:,s],pred[:,s]);st=cmstats(cm);total=cm.sum(0);tt=cmstats(total)
            majority=z['majority_prediction'][:,s];majcm=multicm(y[:,s],np.broadcast_to(majority[:,None,None],(len(y),1,y.shape[-1])))
            majtotal=cmstats(majcm.sum(0))
            support=np.bincount(y[:,s].ravel(),minlength=3);low=0 if scope=='LOPO28' else .025
            for f,model in enumerate(MODELS):
                absent=z['training_support'][:,s]==0
                row=dict(scope=scope,scheme=scheme,model=model,folds=len(y),n_unique_people=28,repeated_test_events=int(tt['n'][f]),
                    correct=int(tt['correct'][f]),accuracy=float(tt['accuracy'][f]),macro_f1=float(tt['macro_f1'][f]),balanced_accuracy=float(tt['balanced_accuracy'][f]),
                    recall_low=float(tt['recall'][f,0]),recall_mid=float(tt['recall'][f,1]),recall_high=float(tt['recall'][f,2]),cm=json.dumps(total[f].tolist()),
                    truth_counts=json.dumps(support.tolist()),mean_split_macro_f1=float(st['macro_f1'][:,f].mean()),
                    split_accuracy_p025=float(np.quantile(st['accuracy'][:,f],.025)),split_accuracy_p975=float(np.quantile(st['accuracy'][:,f],.975)),
                    perfect_splits=int((st['accuracy'][:,f]==1).sum()),majority_accuracy=float(majtotal['accuracy'][0]),
                    majority_macro_f1=float(majtotal['macro_f1'][0]),folds_without_train_high=int(absent[:,2].sum()),
                    unseen_true_class_test_events=int(z['test_class_absent_from_training'][:,s].sum()))
                metricsrows.append(row)
                for pid in ids:
                    i=ids.index(pid);rr,pp=np.where(test==i);truth=y[rr,s,pp];predicted=pred[rr,s,f,pp];probs=p[rr,s,f,pp]
                    participantrows.append(dict(scope=scope,scheme=scheme,model=model,participant_id=pid,evaluations=len(rr),
                        accuracy=float((truth==predicted).mean()),low_truth_rate=float((truth==0).mean()),mid_truth_rate=float((truth==1).mean()),high_truth_rate=float((truth==2).mean()),
                        predicted_low_rate=float((predicted==0).mean()),predicted_mid_rate=float((predicted==1).mean()),predicted_high_rate=float((predicted==2).mean()),
                        score_min=float(z['all_scores'][rr,s,i].min()),score_max=float(z['all_scores'][rr,s,i].max())))
                if scope=='LOPO28':
                    for b in range(28):
                        pid=ids[int(test[b,0])];q=p[b,s,f,0]
                        loporows.append(dict(scheme=scheme,model=model,participant_id=pid,score=float(z['all_scores'][b,s,int(test[b,0])]),
                            truth=LABELS[y[b,s,0]],predicted=LABELS[pred[b,s,f,0]],correct=bool(y[b,s,0]==pred[b,s,f,0]),
                            p_low=q[0],p_mid=q[1],p_high=q[2]))
                else:
                    for b in range(len(y)):splitrows.append(dict(trial=b+1,scheme=scheme,model=model,correct=int(st['correct'][b,f]),accuracy=st['accuracy'][b,f],macro_f1=st['macro_f1'][b,f]))
            for f in [1,2,3,4]:
                ca=pred[:,s,0]==y[:,s];cb=pred[:,s,f]==y[:,s]
                pairs.append(dict(scope=scope,scheme=scheme,model=MODELS[f],reference='text',rescued=int((~ca&cb).sum()),harmed=int((ca&~cb).sum()),both_wrong=int((~ca&~cb).sum()),
                    note='Same scoring labels within comparison. Counts in repeated holdouts are dependent repeated events.'))
            for b in range(len(y)):
                targetrows.append(dict(scope=scope,fold=b+1,scheme=scheme,test_low=int((y[b,s]==0).sum()),test_mid=int((y[b,s]==1).sum()),test_high=int((y[b,s]==2).sum()),
                    train_low=int(z['training_support'][b,s,0]),train_mid=int(z['training_support'][b,s,1]),train_high=int(z['training_support'][b,s,2]),
                    test_labels_different_from_global=int((y[b,s]!=y[b,1]).sum())))
    csv_new('metrics_final.csv',metricsrows);csv_new('participant_metrics_final.csv',participantrows);csv_new('LOPO28_predictions_final.csv',loporows)
    csv_new('holdout_trial_metrics_final.csv',splitrows);csv_new('text_vs_audio_changes_final.csv',pairs);csv_new('scoring_class_support_by_fold.csv',targetrows)
    rank=spearmanr(people['元点数'],people['再採点点数']);trans=np.zeros((3,3),int)
    for a,b in zip(people['元クラスタ'],people['新クラスタ']):trans[LABELS.index(a),LABELS.index(b)]+=1
    json_new('score_diagnostics.json',dict(n_changed=int(people['ラベル変更'].sum()),original_counts=[12,9,7],new_counts=[19,7,2],
        old_new_label_transition=trans.tolist(),raw_weighted_score_spearman=rank.statistic,
        caution='Difficulty weighting is a new target definition, not validated latent knowledge or IRT.'))
    # Helpful new Excel artifact; the source workbook is never edited.
    import openpyxl
    from openpyxl.styles import Font,PatternFill,Alignment
    wb=openpyxl.Workbook();ws=wb.active;ws.title='再採点一覧'
    cols=['participant_id','参加者ID','cohort','元点数','元クラスタ','再採点点数','新クラスタ','ラベル変更'];ws.append(cols)
    for vals in people[cols].itertuples(index=False,name=None):ws.append(tuple(v.item() if hasattr(v,'item') else v for v in vals))
    it=pd.read_csv(HERE/'問題別正答率と新配点.csv');wi=wb.create_sheet('問題別配点');wi.append(list(it.columns))
    for vals in it.itertuples(index=False,name=None):wi.append(tuple(v.item() if hasattr(v,'item') else v for v in vals))
    note=wb.create_sheet('定義と注意');note.append(['項目','内容'])
    for vals in [('正式シート','★考慮無し・28名25問'),('配点','(正答人数+1)/(28+2)の逆数を重みとし、配点合計100へ正規化'),('ラベル','36未満=低、36以上56未満=中、56以上=高。表示丸め前の点数で分類'),('単独音声特徴','内部発話割合。平均連続発話時間ではない'),('注意','これは全28名で定義した再採点表。学習者だけから配点を推定する検証は別集計。元Excelは変更していない。')]:note.append(vals)
    for sheet in wb:
        sheet.freeze_panes='A2';sheet.auto_filter.ref=sheet.dimensions
        for cell in sheet[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='24546D')
        for column in sheet.columns:
            key=column[0].column_letter;sheet.column_dimensions[key].width=min(55,max(16,max(len(str(c.value or '')) for c in column)+3))
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value,float):cell.number_format='0.00'
    wb.save(new_path('再採点_一覧.xlsx'))
    print(pd.DataFrame(metricsrows).query("scheme!='original'")[['scope','scheme','model','accuracy','macro_f1','recall_mid','recall_high','majority_accuracy']].to_string(index=False))


if __name__=='__main__':main()
