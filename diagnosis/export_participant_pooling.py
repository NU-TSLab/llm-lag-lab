"""Export per-person probability comparisons without refitting or editing prior results."""
from pathlib import Path
import numpy as np
import pandas as pd

DIR=Path(__file__).resolve().parent
SRC=DIR/'answer_weight_impact'
SCOPE={'lopo':'28名LOPO','old20_new8':'旧20名で学習→追加8名を評価'}
CL=['低','中','高'];COLS=['p_low','p_mid','p_high'];QS=[f'q{i}' for i in range(1,7)]
METHODS={'confidence':'従来の加重平均','uniform':'6回答を等しい重みで平均',
         'drop_q6':'q6を外して加重平均','drop_heaviest':'その人の最重回答を外して加重平均'}


def main():
    out=SRC/'by_participant'
    a=pd.read_csv(DIR/'tables/answer_predictions.csv')
    a=a[a.model.eq('fusion') & a.scope.isin(SCOPE)]
    ref=pd.read_csv(SRC/'participant_comparison.csv')
    ref=ref[ref.model.eq('fusion')].set_index(['scope','participant_id','aggregation'])
    three=[];heavy=[];error=0.
    for scope in SCOPE:
        for pid,g in a[a.scope.eq(scope)].groupby('participant_id',sort=True):
            x=g.set_index('question_id').loc[QS];p=x[COLS].to_numpy();w=x.weight.to_numpy();top=int(w.argmax())
            assert len(g)==6 and np.allclose(p.sum(1),1) and np.isclose(w.sum(),1)
            base=ref.loc[(scope,pid,'confidence')];q6=no_top=np.arange(6);q6=q6[q6!=5];no_top=no_top[no_top!=top]
            variants={'confidence':(w@p,''),'uniform':(p.mean(0),''),
                      'drop_q6':(np.average(p[q6],axis=0,weights=w[q6]),'q6'),
                      'drop_heaviest':(np.average(p[no_top],axis=0,weights=w[no_top]),QS[top])}
            for k,(z,removed) in variants.items():
                rr=ref.loc[(scope,pid,k)];pred=CL[int(z.argmax())];assert pred==rr.pred
                error=max(error,float(abs(z-rr[COLS].to_numpy(float)).max()))
                result={'評価条件':SCOPE[scope],'被験者ID':pid,'筆記の正解':base.paper_label,
                        '集約方法':METHODS[k],'外した回答':removed,'低(%)':round(100*z[0],3),
                        '中(%)':round(100*z[1],3),'高(%)':round(100*z[2],3),
                        '最終判定':pred,'正誤':'正解' if pred==base.paper_label else '誤分類',
                        '従来判定':base.pred,'判定の変化':'なし' if base.pred==pred else f'{base.pred}→{pred}',
                        '従来のq6重み(%)':round(100*w[5],3),
                        '従来の最重回答':QS[top],'従来の最大重み(%)':round(100*w[top],3)}
                if k=='drop_heaviest':heavy.append(result)
                else:three.append(result)
    assert len(three)==108 and len(heavy)==36 and error<1e-12
    out.mkdir(exist_ok=False)
    for name,rows in [('同じ3方式_全被験者.csv',three),('最重回答除外_全被験者.csv',heavy)]:
        pd.DataFrame(rows).to_csv(out/name,index=False,encoding='utf-8-sig')
    print(f'36 person-by-evaluation results; {len(three)} direct comparisons, {len(heavy)} supplementary comparisons; max discrepancy {error:.3g}')


if __name__=='__main__':main()
