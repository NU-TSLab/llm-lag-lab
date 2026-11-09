"""Illustrative prospective independent-participant paired-test power, not a data-fitted claim."""
from common import *
from scipy.stats import binom,binomtest

def conditional_power(max_n,rescue,harm,alpha=.05):
    discord=rescue+harm;q=rescue/discord;out=np.zeros(max_n+1)
    for d in range(1,max_n+1):
        lower=np.arange(d//2+1);valid=lower[2*binom.cdf(lower,d,.5)<=alpha]
        if len(valid):
            k=int(valid[-1]);out[d]=binom.cdf(k,d,q)+binom.sf(d-k-1,d,q)
            # Small-n check against the exact binomial p-value API used for paired discordance.
            if d<=40:
                expected=sum(binom.pmf(r,d,q) for r in range(d+1) if binomtest(r,d,.5).pvalue<=alpha)
                assert np.isclose(out[d],expected)
    return discord,out

def main():
    scenarios=[('gain10_discord20',.15,.05),('gain15_discord25',.20,.05),('gain20_discord30',.25,.05),('gain10_no_harm',.10,0.)];rows=[];summary=[]
    for label,rescue,harm in scenarios:
        discord,cp=conditional_power(1000,rescue,harm)
        powers=[]
        for n in range(5,1001):
            value=float(binom.pmf(np.arange(n+1),n,discord)@cp[:n+1]);powers.append((n,value));rows.append(dict(scenario=label,n_people=n,rescue_probability=rescue,harm_probability=harm,accuracy_gain=rescue-harm,power=value,alpha=.05))
        first=next((n for n,power in powers if power>=.8),None);summary.append(dict(scenario=label,rescue_probability=rescue,harm_probability=harm,accuracy_gain=rescue-harm,n_for_80_percent_power=first,
            **{f'power_n{n}':next(p for nn,p in powers if nn==n) for n in [8,20,28,40,60,100]}))
    csv_new('future_design/paired_power_curves.csv',rows);csv_new('future_design/paired_power_summary.csv',summary)
    md_new('future_design/人数設計の注意.md','これは実測された改善率を当てはめた必要人数ではない。独立な新規参加者で救済・悪化が指定確率で起きると仮定した例示。参加者ごとのテキストと統合の正誤を比較し、両側α=.05の正確McNemar検定（不一致者内の二項検定）で80%の検出力となる最初の人数を算出。人の6回答は独立な6人として数えない。複数の最終モデルを試す場合や群内相関がある場合の補正は含まず、人数を保証するものではない。実験時間制約で人数が足りない場合は、効果の区間を示すパイロット検証として位置付ける。')
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main()
