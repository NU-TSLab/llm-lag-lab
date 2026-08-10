#!/usr/bin/env python3
"""Evaluate explicit-no-answer selective fusion, cascade and rule-gated fusion."""
from __future__ import annotations
import csv,json,re
from collections import defaultdict
from pathlib import Path
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score
HERE=Path(__file__).resolve().parent;SOURCE=HERE/'best_model_predictions_all_120_answers.csv';LABELS=['低','中','高'];NUM={'低':1,'中':2,'高':3}
NO_ANSWER=re.compile(r'(?:わかりません|分かりません|わからない|分からない|忘れました|忘れた|覚えていません|覚えてない|覚えてません|思い出せません|知りません|全く覚えてない)')
def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def compact(text):return re.sub(r'[\s、。,.，．!！?？・…ー〜～「」『』（）()]+','',text)
def hard_no_answer(text):
 """Label-independent, conservative complete-no-answer rule."""
 return bool(NO_ANSWER.search(text)) and len(compact(text))<=40
def label(score,lo=1.3,hi=2.2):return '低' if score<=lo else '中' if score<=hi else '高'
def metrics(rows,method):
 y=[r['true_label'] for r in rows];p=[r[method+'_prediction'] for r in rows]
 return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(y),'accuracy':accuracy_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist(),'per_class_recall':{l:sum(a==l and b==l for a,b in zip(y,p))/sum(a==l for a in y) for l in LABELS}}
def main():
 answers=read(SOURCE);groups=defaultdict(list);audit=[]
 for r in answers:
  lang=float(r['language_score_70sentence_30vocabulary']);audio=float(r['legacy_audio_score']);base=.5*lang+.5*audio;hard=hard_no_answer(r['corrected_transcription'])
  selective=lang if hard else base
  cascade=1.0 if hard else float(NUM[label(base)])
  # Asymmetric gate: explicit non-answer is fixed low; audio verifies text-high candidates,
  # while ambiguous non-high answers receive only a limited 25% audio contribution.
  gated=1.0 if hard else (.5*lang+.5*audio if lang>=1.7 else .75*lang+.25*audio)
  x={**r,'hard_no_answer':hard,'baseline_answer_score':base,'selective_answer_score':selective,'cascade_answer_ordinal':cascade,'gated_answer_score':gated}
  groups[r['participant_id']].append(x)
  if hard:audit.append({'audio_file':r['audio_file'],'participant_id':r['participant_id'],'question_no':r['question_no'],'true_label':r['true_label'],'transcript':r['corrected_transcription'],'language_score':lang,'audio_score':audio,'baseline_answer_prediction':label(base),'selective_answer_prediction':label(selective),'cascade_answer_ordinal':cascade,'gated_answer_prediction':label(gated)})
 participants=[];answer_output=[]
 for pid,rs in sorted(groups.items()):
  true=rs[0]['true_label'];scores={
   'baseline':sum(x['baseline_answer_score'] for x in rs)/len(rs),
   'selective':sum(x['selective_answer_score'] for x in rs)/len(rs),
   'cascade':sum(x['cascade_answer_ordinal'] for x in rs)/len(rs),
   'gated':sum(x['gated_answer_score'] for x in rs)/len(rs)}
  preds={'baseline':label(scores['baseline']),'selective':label(scores['selective']),'cascade':label(scores['cascade'],1.5,2.5),'gated':label(scores['gated'])}
  pr={'participant_id':pid,'test_score':rs[0]['test_score'],'true_label':true,'hard_no_answer_count':sum(x['hard_no_answer'] for x in rs)}
  for m in scores:pr[m+'_score']=scores[m];pr[m+'_prediction']=preds[m];pr[m+'_correct']=preds[m]==true
  participants.append(pr)
  for x in rs:
   answer_output.append({'audio_file':x['audio_file'],'participant_id':pid,'question_no':x['question_no'],'true_label':true,'hard_no_answer':x['hard_no_answer'],'transcript':x['corrected_transcription'],'language_score':x['language_score_70sentence_30vocabulary'],'audio_score':x['legacy_audio_score'],'baseline_answer_score':x['baseline_answer_score'],'selective_answer_score':x['selective_answer_score'],'cascade_answer_ordinal':x['cascade_answer_ordinal'],'gated_answer_score':x['gated_answer_score'],'baseline_participant_prediction':preds['baseline'],'selective_participant_prediction':preds['selective'],'cascade_participant_prediction':preds['cascade'],'gated_participant_prediction':preds['gated']})
 def write(path,rows):
  with path.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 write(HERE/'text_first_no_answer_audit.csv',audit);write(HERE/'text_first_cascade_answer_results.csv',answer_output);write(HERE/'text_first_cascade_participant_results.csv',participants)
 report={'rule':{'pattern':NO_ANSWER.pattern,'compact_character_limit':40,'uses_true_label':False,'detected_answers':len(audit)},'methods':{m:metrics(participants,m) for m in ('baseline','selective','cascade','gated')}}
 for m in ('selective','cascade','gated'):
  b=sum(r['baseline_correct'] and not r[m+'_correct'] for r in participants);c=sum(not r['baseline_correct'] and r[m+'_correct'] for r in participants);report['methods'][m]['paired_vs_baseline']={'baseline_only_correct':b,'method_only_correct':c,'mcnemar_exact_p':binomtest(min(b,c),b+c,.5).pvalue if b+c else 1.0}
 (HERE/'text_first_cascade_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=float),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2,default=float))
if __name__=='__main__':main()
