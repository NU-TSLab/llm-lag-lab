"""Does audio help when an explicit nonanswer phrase is absent? Train/test exclusions match."""
from common import *
from sparse_text_control import SparseData
from text_length_control import LengthData

class EligibleData(Data):
    def __init__(self):
        super().__init__();f=pd.read_csv(OUT/'text_length/input_features.csv');f=self.frame[['participant_id','question_id']].merge(f,on=['participant_id','question_id'],validate='one_to_one');self.eligible=f.noanswer_phrase_present.to_numpy()==0
    def rows(self,people):return np.flatnonzero(np.isin(self.who,list(people))&self.eligible)

class EligibleSparse(SparseData):
    def __init__(self):
        super().__init__();f=pd.read_csv(OUT/'text_length/input_features.csv');f=self.frame[['participant_id','question_id']].merge(f,on=['participant_id','question_id'],validate='one_to_one');self.eligible=f.noanswer_phrase_present.to_numpy()==0
    def rows(self,people):return np.flatnonzero(np.isin(self.who,list(people))&self.eligible)

def main():
    rows=[];choices=[]
    for constructor,families in [(EligibleData,['question_text','question_audio','question_fusion','question_fusion_activity','question_fusion_temporal5']),(EligibleSparse,['q_tfidf','q_tfidf_audio'])]:
        d=constructor();assert len(d.rows(range(28)))==118 and all(len(d.rows([p]))>0 for p in range(28));ev=Evaluator(d,d.y)
        for scope in ['all28_LOPO','old20_to_new8']:
            for nested in [False,True]:
                rr,cc=ev.evaluate(scope,families,nested);rows+=rr;choices+=cc
        print('no-explicit-nonanswer subset complete',constructor.__name__,flush=True)
    frame=pd.DataFrame(rows);summary=[]
    for key,z in frame.groupby(['scope','stage','family']):summary.append(dict(zip(['scope','stage','family'],key),**metric([LABELS.index(x) for x in z.truth],[LABELS.index(x) for x in z.predicted])))
    csv_new('nonanswer_subset/predictions.csv',frame);csv_new('nonanswer_subset/metrics.csv',summary);csv_new('nonanswer_subset/choices.csv',choices)
    # Existing full-data OOF predictions restricted at evaluation only, not retrained.
    primary=pd.read_csv(OUT/'main/answer_predictions.csv');keys=d.frame.loc[d.eligible,['participant_id','question_id']];sub=primary.merge(keys,on=['participant_id','question_id'],validate='many_to_one');conditional=[]
    for key,z in sub.groupby(['scope','stage','family']):conditional.append(dict(zip(['scope','stage','family'],key),**metric([LABELS.index(x) for x in z.truth],[LABELS.index(x) for x in z.predicted])))
    csv_new('nonanswer_subset/full_training_conditional_metrics.csv',conditional)
    md_new('nonanswer_subset/注意事項.md','既存の不明表現正規表現を含まない118回答へ対象を限定した。50回答のうち低47・中3であり、無回答そのものを人間が新規に確定した分割ではない。部分説明中の「分からない」も除外され得る。主比較は学習・評価の両方を限定した再学習、別CSVは元の全回答学習モデルの評価先だけを限定した集計。元の168回答全体精度の改善とは呼ばず、別の適用範囲の診断とする。')
    print(pd.DataFrame(summary).query("stage=='nested'")[['scope','family','correct','n','macro_f1']].to_string(index=False))
if __name__=='__main__':main()
