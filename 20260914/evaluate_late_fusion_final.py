from pathlib import Path
import sys,json
import pandas as pd
ROOT=Path('/home/ts-lab/LLM/LLM_Main');sys.path.insert(0,str(ROOT/'20260914'))
import evaluate_text_comprehensive_audio_fusion as e
from search_audio_feature_combinations import load_data,LABEL_ORDER
OUT=ROOT/'20260914'/'text_comprehensive_audio_fusion'
def main():
 ids,y,mats,_=load_data();d=pd.read_csv(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv',encoding='utf-8-sig').set_index('participant_id');T=d.loc[ids,['sentence_score','vocabulary_score']].reset_index(drop=True);A=mats['回答6件の中央値'].reset_index(drop=True)
 p,f=e.outer_eval(T,A,y,'late');m=e.met(y,p)
 for z in f:z['participant_id']=ids[z['test_index']];z['method']='テキスト＋音声中央値・後期確率融合'
 pd.DataFrame(f).to_csv(OUT/'late_fusion_final_folds.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame({'participant_id':ids,'true_label':[LABEL_ORDER[i] for i in y],'predicted_label':[LABEL_ORDER[i] for i in p],'correct':p==y}).to_csv(OUT/'late_fusion_final_predictions.csv',index=False,encoding='utf-8-sig')
 (OUT/'late_fusion_final_result.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(m,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
