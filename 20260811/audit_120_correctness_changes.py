#!/usr/bin/env python3
"""120回答について既存推定と各改善手法の正誤入れ替わりを監査する。"""
import csv,json
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def lab(x,lo=1.3,hi=2.2):x=float(x);return '低' if x<=lo else '中' if x<=hi else '高'
def main():
 base=read(ROOT/'20260810/best_model_predictions_all_120_answers.csv');cascade={r['audio_file']:r for r in read(ROOT/'20260810/text_first_cascade_answer_results.csv')}
 methods={}
 for r in read(HERE/'exhaustive_nested_predictions.csv'):methods.setdefault('normal_'+r['method'],{})[r['participant_id']]=r['prediction']
 for r in read(HERE/'normalized_embedding_predictions.csv'):methods.setdefault('embedding_'+r['method'],{})[r['participant_id']]=r['prediction']
 rows=[]
 for r in base:
  c=cascade[r['audio_file']];true=r['true_label'];preds={
   'baseline_answer':r['answer_level_predicted_label_diagnostic'],
   'selective_answer':lab(c['selective_answer_score']),
   'cascade_answer':lab(c['cascade_answer_ordinal'],1.5,2.5),
   'gated_answer':lab(c['gated_answer_score']),
   'baseline_participant':r['participant_final_predicted_label'],
  }
  for name,byid in methods.items():preds[name]=byid[r['participant_id']]
  out={'audio_file':r['audio_file'],'participant_id':r['participant_id'],'question_no':r['question_no'],'true_label':true,**{k+'_prediction':v for k,v in preds.items()},**{k+'_correct':v==true for k,v in preds.items()}}
  rows.append(out)
 with (HERE/'120件_正誤変化監査.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summary={}
 comparisons=[('selective_answer','baseline_answer'),('cascade_answer','baseline_answer'),('gated_answer','baseline_answer')]+[(k,'baseline_participant') for k in methods]
 for alt,ref in comparisons:
  count=Counter();affected=set();examples=[]
  for r in rows:
   before=r[ref+'_correct'];after=r[alt+'_correct'];state=('correct_to_wrong' if before and not after else 'wrong_to_correct' if not before and after else 'unchanged_correct' if before else 'unchanged_wrong');count[state]+=1
   if before!=after:affected.add(r['participant_id']);examples.append(r['audio_file'])
  summary[alt]={'comparison_reference':ref,**{k:count[k] for k in ('unchanged_correct','wrong_to_correct','correct_to_wrong','unchanged_wrong')},'net_correct_change':count['wrong_to_correct']-count['correct_to_wrong'],'affected_participants':len(affected),'changed_audio_files':examples}
 (HERE/'120件_正誤変化サマリー.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
