"""Prepare a new blinded-to-scores/content-AI-labels review packet; no human judgment fabricated."""
from common import *

QUESTIONS={
 'q1':'シリコン型と比べたペロブスカイト太陽電池のメリットは何か。',
 'q2':'室温程度で電荷を分離できる理由は何か（光発電であり熱だけで発電するわけではない）。',
 'q3':'電子輸送層ETLと正孔輸送層HTLは、それぞれ何を行うか。',
 'q4':'水に弱い理由は何か。',
 'q5':'ヒステリシス現象とは何か。',
 'q6':'鉛をスズに替える際の技術的弱点は何か。'}

def main():
    disagreement=pd.read_csv(OUT/'labels/disagreements_for_review.csv');full=pd.read_csv(SOURCE/'新規_回答内容ラベル168.csv');rng=np.random.default_rng(2026110907)
    selected=set(zip(disagreement.participant_id,disagreement.question_id));rows=[]
    for r in disagreement.itertuples():rows.append(dict(participant_id=r.participant_id,question_id=r.question_id,selection='prior_AI_disagreement'))
    for q,z in full.groupby('question_id'):
        remain=z[[tuple(x) not in selected for x in zip(z.participant_id,z.question_id)]];ii=rng.choice(len(remain),2,replace=False)
        for r in remain.iloc[ii].itertuples():rows.append(dict(participant_id=r.participant_id,question_id=q,selection='random_remaining_per_question'))
    keys=pd.DataFrame(rows);assert len(keys)==28 and not keys.duplicated(['participant_id','question_id']).any()
    joined=keys.merge(full,on=['participant_id','question_id'],validate='one_to_one');order=rng.permutation(len(joined));joined=joined.iloc[order].reset_index(drop=True)
    joined.insert(0,'review_id',[f'R{i+1:02d}' for i in range(len(joined))])
    csv_new('review_packet/private_selection_key.csv',joined[['review_id','participant_id','question_id','selection']])
    blank=joined[['review_id','participant_id','question_id']].copy();blank['human_label']='';blank['reason']='';blank['asr_uncertain']=''
    csv_new('review_packet/人間確認_記入欄.csv',blank)
    lines=['# 内容採点の確認用セット（未実施）','',
      '28件：以前のAI採点との不一致16件＋残りから設問別に無作為抽出した12件。AIの採点値、被験者の得点、モデル予測は表示しない。抽出の内部キーは別CSV。全体を単純無作為抽出した28件ではないため、この28件の一致率を全168件の正確さとして扱わない。','',
      '低＝無回答・中心説明が誤り。中＝具体的な正しい部分はあるが中核説明が不足・誤りが混在。高＝設問の本質を正しく説明。長さ・流暢さは評価しない。ASRが怪しく採点できない場合は保留とし、原音確認を依頼する。','',
      '質問2・3の原文には誤解を招く表現がある。以下は確認用の説明であり、実際に出題した問題文を変更した記録ではない。質問側の誤りを繰り返しただけで減点せず、回答が説明した役割・因果を評価する。','']
    for r in joined.itertuples():
        lines += [f'## {r.review_id}　{r.participant_id}・{r.question_id}','',f'確認する内容：{QUESTIONS[r.question_id]}','',f'文字起こし（原文のまま）：{r.transcript_original}','',
          '人間の判定：［低／中／高／保留］','判断理由：','ASR誤変換・原音確認の必要性：','']
    md_new('review_packet/採点確認用_28件.md','\n'.join(lines))
    print('Prepared28 unfilled human review items; no human ratings fabricated',flush=True)
if __name__=='__main__':main()
