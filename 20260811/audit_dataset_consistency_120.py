#!/usr/bin/env python3
"""120回答の技術的使用可否と、参加者総合ラベルとの回答単位整合性を監査する。"""
from __future__ import annotations
import csv,json,math,re
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;OUT=ROOT/'20260811'
NO=re.compile(r'(?:わかりません|分かりません|わからない|分からない|忘れました|忘れた|覚えていません|覚えてない|覚えてません|思い出せません|知りません|全く覚えてない)')
UNCERT=re.compile(r'(?:わか|分か|覚えて|忘れ|自信|たぶん|多分|と思う|気がする|すみません)')
CONCEPTS={1:[('低温','150℃','高温.*不要'),('薄','軽量','ナノ'),('コスト','安','量産','印刷','塗布'),('変換効率','光吸収','効率')],2:[('誘電率','有電率'),('電子.*正孔','電子.*ホール','自由電子'),('分離','再結合しにく'),('室温','低温')],3:[('電子輸送層','電子.*運','電子.*回収','電子.*移動'),('正孔輸送層','正孔.*運','ホール.*運','正孔.*移動'),('電荷','抽出','輸送')],4:[('水','水分','湿'),('メチルアンモニウム','親水','水素結合'),('反応','分解','構造.*変','劣化')],5:[('ヒステリシス','ヒステリス'),('電流.*電圧','I.V','曲線'),('順方向.*逆方向','一致しな','方向'),('イオン移動','測定','不安定')],6:[('スズ','錫','Sn'),('2価.*4価','二価.*四価','酸化'),('劣化','安定','効率.*低','自己ドーピング')]}
AUDIO=['MFCC7_標準偏差','0.5秒超ポーズ数','MFCC11_最小','MFCC6_標準偏差','沈黙時間割合','最初の発話開始位置割合','発話時間割合']
def read(p,e='utf-8-sig'):
 with open(p,encoding=e,newline='') as f:return list(csv.DictReader(f))
def compact(t):return re.sub(r'[\s、。,.，．!！?？・…ー〜～「」『』（）()]','',t)
def concept(t,q):return sum(any(re.search(p,t,re.I) for p in g) for g in CONCEPTS[q])/len(CONCEPTS[q])
def main():
 base=read(ROOT/'20260810/best_model_predictions_all_120_answers.csv');raw={r['ファイル名']:r for r in read(ROOT/'0618_features.csv')};rows=[]
 for r in base:
  name=r['audio_file'];x=raw[name];text=r['corrected_transcription'];q=int(r['question_no']);length=len(compact(text));c=concept(text,q);hard=bool(NO.search(text)) and length<=40;finite=all(math.isfinite(float(x[f])) for f in AUDIO);technical=Path(ROOT/'audio_inputs'/name).is_file() and float(x['音声長_秒'])>0 and not x['処理エラーメッセージ'].strip() and finite
  label=r['true_label'];status='unflagged';reason='明確な回答単位不整合を自動検出せず'
  if label=='高' and hard:status='clear_mismatch';reason='総合ラベルは高だが、当該回答は明確な不回答'
  elif label=='低' and c>=.75 and length>=30:status='inverse_mismatch_candidate';reason='総合ラベルは低だが、当該設問の主要概念を75%以上検出'
  elif label=='中' and hard:status='review';reason='総合ラベルは中だが、当該回答は明確な不回答'
  elif label=='低' and c>=.5 and length>=30:status='review';reason='総合ラベルは低だが、当該設問の主要概念を50%以上検出'
  elif label=='高' and c==0 and (hard or (length<=40 and UNCERT.search(text))):status='review';reason='総合ラベルは高だが、概念検出0かつ短い不確実回答'
  response_use='exclude_candidate' if status in ('clear_mismatch','inverse_mismatch_candidate') else 'manual_review' if status=='review' else 'provisional_use'
  rows.append({'audio_file':name,'participant_id':r['participant_id'],'question_no':q,'test_score':r['test_score'],'participant_true_label':label,'duration_seconds':x['音声長_秒'],'technical_usable':technical,'explicit_no_answer':hard,'compact_length':length,'required_concept_coverage':c,'uncertainty_expression':bool(UNCERT.search(text)),'consistency_status':status,'reason':reason,'participant_level_grouped_use':'use' if technical else 'exclude','response_level_use_with_participant_label':response_use,'transcription':text})
 with (OUT/'dataset_consistency_audit_120.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 strict=[r for r in rows if r['technical_usable'] and r['response_level_use_with_participant_label']=='provisional_use']
 with (OUT/'provisional_response_level_usable.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(strict)
 flagged=[r for r in rows if r['consistency_status']!='unflagged'];by=defaultdict(lambda:Counter())
 for r in rows:by[r['participant_id']][r['consistency_status']]+=1
 report={'total_responses':len(rows),'participants':len({r['participant_id'] for r in rows}),'technical_usable':sum(r['technical_usable'] for r in rows),'technical_excluded':sum(not r['technical_usable'] for r in rows),'status_counts':Counter(r['consistency_status'] for r in rows),'explicit_no_answer':{'total':sum(r['explicit_no_answer'] for r in rows),'by_participant_label':Counter(r['participant_true_label'] for r in rows if r['explicit_no_answer'])},'strict_exclusion_candidates':sum(r['response_level_use_with_participant_label']=='exclude_candidate' for r in rows),'manual_review':sum(r['response_level_use_with_participant_label']=='manual_review' for r in rows),'provisional_response_level_usable':len(strict),'participant_level_recommendation':'技術的には120件全て使用可。6回答を一組として参加者総合ラベルを推定する用途では、不回答も情報なので削除しない。','response_level_recommendation':'参加者総合ラベルを個別回答の正解ラベルとして学習することは非推奨。exclude_candidateは少なくとも個別ラベル学習から外し、全120件へ設問別人手ラベルを付与する。','flagged':flagged,'participant_flag_counts':{p:dict(c) for p,c in by.items() if sum(c.values())-c['unflagged']>0}}
 (OUT/'dataset_consistency_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=int),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k not in ('flagged','participant_flag_counts')},ensure_ascii=False,indent=2,default=int))
if __name__=='__main__':main()
