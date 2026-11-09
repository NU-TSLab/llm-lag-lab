"""Oracle LP diagnosis: can any nonnegative answer weights recover the true person class?
Uses truth for diagnosis only, never for prediction or model selection.
"""
from study import *
from scipy.optimize import linprog

def optimal_margin(p,truth,cap):
    # Variables w1..w6, margin. Maximize the minimum true-minus-rival probability gap.
    other=[j for j in range(3) if j!=truth];A=np.array([np.r_[-(p[:,truth]-p[:,j]),1.] for j in other]);c=np.r_[np.zeros(6),-1.]
    result=linprog(c,A_ub=A,b_ub=np.zeros(2),A_eq=np.array([np.r_[np.ones(6),0.]]),b_eq=[1.],bounds=[(0,cap)]*6+[(None,None)],method='highs')
    assert result.success;w=result.x[:6];margin=float(result.x[-1]);actual=float(min(w@(p[:,truth]-p[:,j]) for j in other))
    assert np.isclose(actual,margin,atol=1e-8) and abs(w.sum()-1)<1e-8 and w.max()<=cap+1e-8
    return margin,w

def main():
    d=FollowData();e=Engine(d);rows=[]
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for train,test in d.splits(scope):
            for family in ['text','audio','fusion','fusion_activity']:
                for person in test:
                    ix=d.person_rows[person];p=e.raw(train,family)[ix];truth=int(e.py[person]);baseline=aggregate(p).argmax()
                    for label,cap in [('unrestricted',1.),('cap033',1/3),('cap025',.25)]:
                        margin,w=optimal_margin(p,truth,cap);rows.append(dict(scope=scope,family=family,participant_id=d.ids[person],truth=LABELS[truth],baseline_predicted=LABELS[baseline],baseline_correct=bool(baseline==truth),constraint=label,
                          oracle_correct_possible=bool(margin>1e-8),maximum_true_class_margin=margin,oracle_weights=json.dumps(w.tolist()),n_individual_correct_votes=int((p.argmax(1)==truth).sum())))
    f=pd.DataFrame(rows);csv_new('feasibility/person_diagnosis.csv',f);summary=[]
    for key,z in f.groupby(['scope','family','constraint']):summary.append(dict(zip(['scope','family','constraint'],key),n_people=len(z),baseline_correct=int(z.baseline_correct.sum()),oracle_possible=int(z.oracle_correct_possible.sum()),
       baseline_wrong_and_possible=int((~z.baseline_correct&z.oracle_correct_possible).sum()),baseline_wrong_and_impossible=int((~z.baseline_correct&~z.oracle_correct_possible).sum())))
    csv_new('feasibility/summary.csv',summary)
    md_new('feasibility/解釈.md','正解を知ったうえで、6回答の確率の重みを線形計画法で最適化した診断である。正解確率が他の各クラスより大きくなる最小差を最大化した。重み非負・合計1・各重み上限1または1/3または1/4。最大差が正ならその制約で正解可能、負なら同じ回答確率の重みを変えるだけでは不可能。0付近の同点は正解可能と断定しない。これは採用可能な推論ルールでも、未知データ精度でも、研究全体の限界精度でもない。最適重みを実運用へ転用しない。')
    print(pd.DataFrame(summary).query("scope=='old20_to_new8'").to_string(index=False))
if __name__=='__main__':main()
