"""Descriptive paper-test internal consistency, including the score-range-matched old group."""
from common import *

def coefficient(x):
    total=x.sum(1);var=total.var(ddof=1)
    return float(x.shape[1]/(x.shape[1]-1)*(1-x.var(axis=0,ddof=1).sum()/var)) if var>0 else np.nan

def main():
    d=Data();spec=importlib.util.spec_from_file_location('readonly_paper_reliability',ROOT/'20261023/oral_answer_paper_proxy/evaluate.py');paper=importlib.util.module_from_spec(spec);spec.loader.exec_module(paper);records,discrepancies=paper.load_paper()
    values={r['participant_id']:np.array([r['items'][i] for i in range(1,26)]) for r in records};X=np.array([values[p] for p in d.ids]);scores=4*X.sum(1);old_range=np.array([i for i in d.old if scores[d.new].min()<=scores[i]<=scores[d.new].max()]);rng=np.random.default_rng(2026110909);rows=[];items=[];bootstrap=[]
    for name,ix in [('all28',np.arange(28)),('old20',d.old),('new8',d.new),('old20_score_range_matched',old_range)]:
        x=X[ix];total=x.sum(1);observed=coefficient(x);boot=[]
        for iteration in range(5000):
            selected=rng.integers(0,len(ix),len(ix));alpha=coefficient(x[selected])
            if np.isfinite(alpha):boot.append(alpha)
            bootstrap.append(dict(scope=name,iteration=iteration+1,alpha=alpha))
        rows.append(dict(scope=name,n_people=len(ix),n_items=25,score_min=int(scores[ix].min()),score_max=int(scores[ix].max()),alpha=observed,bootstrap_low=float(np.quantile(boot,.025)),bootstrap_high=float(np.quantile(boot,.975)),valid_bootstrap=len(boot),varying_items=int((x.var(0)>0).sum())))
        for j in range(25):
            rest=total-x[:,j];r=float(np.corrcoef(x[:,j],rest)[0,1]) if x[:,j].std()>0 and rest.std()>0 else np.nan
            items.append(dict(scope=name,item=j+1,correct_rate=float(x[:,j].mean()),corrected_item_total_correlation=r))
    sampled=[]
    for iteration in range(5000):
        ix=rng.choice(d.old,8,replace=False);sampled.append(dict(iteration=iteration+1,n_people=8,score_range=int(np.ptp(scores[ix])),alpha=coefficient(X[ix])))
    csv_new('paper_reliability/summary.csv',rows);csv_new('paper_reliability/item_statistics.csv',items);csv_new('paper_reliability/bootstrap.csv',bootstrap);csv_new('paper_reliability/old20_random8.csv',sampled)
    md_new('paper_reliability/解釈の制約.md','正式な★考慮無しの25項目の正誤を再利用。α＝K/(K−1)×(1−項目分散和/合計点分散)。二値項目でのKR-20に対応する内部一貫性の記述であり、理解度を正しく測る妥当性の証明ではない。人数8名・得点範囲制限・項目間の内容差で推定値は大きく変わり得る。負のαだけで8名のデータが不良、全テストが無効とは判断しない。αが高くなる項目を後付け削除して正式得点を変更しない。ブートストラップの全員同点で未定義になった標本は欠測として数を報告する。')
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
