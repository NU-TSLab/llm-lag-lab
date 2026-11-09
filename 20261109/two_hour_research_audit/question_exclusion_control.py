"""Remove ambiguous question groups from BOTH training and evaluation; no original data edits."""
from common import *
import warnings

class QuestionSubsetData(Data):
    def __init__(self,questions):
        super().__init__();self.keep=np.isin(self.q,questions)
    def rows(self,people):return np.flatnonzero(np.isin(self.who,list(people))&self.keep)
    def center(self,x,tr):
        x=np.asarray(x,float).copy()
        for q in range(6):
            ix=tr[self.q[tr]==q]
            if len(ix):x[self.q==q]-=np.median(x[ix],axis=0)
        return x
    def inputs(self,train,family):
        tr=self.rows(train);answer=self.v[self.g['aidx']];baseline=self.v[self.g['nidx']]
        floor=np.maximum(np.median(abs(baseline[tr]),axis=0)*.1,.001);core=self.center((answer-baseline)/(abs(baseline)+floor),tr)
        if family=='question_text':return np.c_[self.Q,self.text]
        if family=='question_fusion':return np.c_[self.Q,self.text,core]
        S=self.center(np.log1p(self.S),tr)
        if family=='question_fusion_activity':return np.c_[self.Q,self.text,core,S]
        if family=='question_fusion_temporal5':return np.c_[self.Q,self.text,core,S,self.center(np.log1p(10*self.N/np.maximum(self.S,.01)),tr)]
        raise ValueError(family)

def main():
    allrows=[];allchoices=[]
    for name,questions in [('without_q2_q3',[0,3,4,5]),('without_q5',[0,1,2,3,5])]:
        d=QuestionSubsetData(questions);ev=Evaluator(d,d.y);families=['question_text','question_fusion','question_fusion_activity','question_fusion_temporal5']
        for scope in ['all28_LOPO','old20_to_new8']:
            for nested in [False,True]:
                rr,cc=ev.evaluate(scope,families,nested)
                for r in rr:r['question_subset']=name
                for r in cc:r['question_subset']=name
                allrows+=rr;allchoices+=cc
        print('question exclusion completed',name,flush=True)
    p=pd.DataFrame(allrows);rows=[]
    for keys,z in p.groupby(['question_subset','scope','stage','family']):rows.append(dict(zip(['question_subset','scope','stage','family'],keys),**metric([LABELS.index(x) for x in z.truth],[LABELS.index(x) for x in z.predicted])))
    csv_new('question_exclusion/predictions.csv',p);csv_new('question_exclusion/metrics.csv',rows);csv_new('question_exclusion/choices.csv',allchoices)
    md_new('question_exclusion/解釈.md','q2/q3を除く比較は質問文の不適切な表現への依存を見る補助分析。q5を除く比較は今回の暫定採点で高が0件の設問への依存を見る補助分析。両者とも学習・評価から同じ設問を除いて再学習した。対象の問題が変わるため元の168回答精度へ直接加算・代替しない。高精度になる方を正式な採点対象として後付け採用しない。')
    print(pd.DataFrame(rows).query("stage=='nested'")[['question_subset','scope','family','correct','n','macro_f1']].to_string(index=False))
if __name__=='__main__':main()
